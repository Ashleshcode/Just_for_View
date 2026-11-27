"""Runs the synthetic e2e integrity script (software test only)."""

from __future__ import annotations

import runpy
from pathlib import Path


def test_synthetic_e2e():
    script = Path(__file__).resolve().parents[1] / "scripts" / "synthetic_e2e.py"
    runpy.run_path(str(script), run_name="__not_main__")
    # Execute main explicitly
    ns = runpy.run_path(str(script), run_name="__synth__")
    ns["main"]()
