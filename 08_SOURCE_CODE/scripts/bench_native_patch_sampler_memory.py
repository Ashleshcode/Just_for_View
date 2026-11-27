#!/usr/bin/env python
"""Bounded sampler memory/perf benchmark (no training / no inference)."""

from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np

from synthrad_sct.data.patch_sampling import (
    build_eligible_origin_index,
    exhaustive_eligible_origins_reference,
    sample_uniform_origin,
)


def _rss_mb() -> float:
    """Best-effort process RSS in MiB (Windows-friendly, no psutil dependency)."""
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        return float(counters.WorkingSetSize) / (1024 * 1024)
    except Exception:
        return float("nan")


def _make_body(h: int, w: int, fill: float = 0.7) -> np.ndarray:
    body = np.zeros((h, w), dtype=np.float32)
    y0 = int((1 - fill) * 0.5 * h)
    x0 = int((1 - fill) * 0.5 * w)
    body[y0 : h - y0, x0 : w - x0] = 1.0
    return body


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    cases = [
        {"name": "small_120x100", "hw": (120, 100), "patch": 64, "halo": 16},
        {"name": "mid_256x256", "hw": (256, 256), "patch": 128, "halo": 64},
        {"name": "large_390x597", "hw": (390, 597), "patch": 256, "halo": 128},
        {"name": "wide_450x500", "hw": (450, 500), "patch": 256, "halo": 128},
    ]
    results = {"rss_start_mb": _rss_mb(), "cases": []}

    for case in cases:
        h, w = case["hw"]
        body = _make_body(h, w)
        tracemalloc.start()
        t0 = time.perf_counter()
        idx = build_eligible_origin_index(
            body, patch_size=case["patch"], halo=case["halo"], min_body_fraction=0.05
        )
        build_s = time.perf_counter() - t0
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Optional exhaustive compare only when tiny
        match = None
        if h * w <= 20_000 and case["patch"] <= 64:
            ref = exhaustive_eligible_origins_reference(
                body, patch_size=case["patch"], halo=case["halo"], min_body_fraction=0.05
            )
            match = idx.to_list() == ref

        rng = np.random.default_rng(0)
        n_draws = 1000
        t1 = time.perf_counter()
        for _ in range(n_draws):
            sample_uniform_origin(idx, rng)
        sample_s = time.perf_counter() - t1

        # Old-style full list materialization cost (only when safe)
        list_bytes = None
        list_s = None
        if idx.total <= 50_000:
            t2 = time.perf_counter()
            lst = idx.to_list()
            list_s = time.perf_counter() - t2
            list_bytes = len(lst) * 56  # rough Python tuple overhead estimate

        row = {
            **case,
            "eligible_total": int(idx.total),
            "build_s": build_s,
            "tracemalloc_peak_bytes": int(peak),
            "rss_after_build_mb": _rss_mb(),
            "sample_1000_s": sample_s,
            "per_1000_draw_s": sample_s,
            "exhaustive_match": match,
            "materialize_list_s": list_s,
            "materialize_list_est_bytes": list_bytes,
            "csr_flat_x_bytes": int(idx.flat_x.nbytes),
            "row_counts_bytes": int(idx.row_counts.nbytes),
        }
        results["cases"].append(row)
        print(json.dumps(row, indent=2))

    results["rss_end_mb"] = _rss_mb()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
