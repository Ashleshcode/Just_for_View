#!/usr/bin/env python
"""Read-only project storage report. Never deletes or modifies files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from synthrad_sct.utils.storage_guard import run_storage_report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=None, help="Project root (default: auto-detect)")
    p.add_argument("--json-out", default=None, help="Optional path to write JSON report")
    args = p.parse_args()
    root = Path(args.root) if args.root else None
    report = run_storage_report(root)
    text = json.dumps(report, indent=2)
    print(text)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"Wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
