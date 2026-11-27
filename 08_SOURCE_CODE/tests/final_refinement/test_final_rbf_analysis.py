"""Synthetic end-to-end check of the predeclared analysis + screen (no real data)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from synthrad_sct.final_refinement.analysis import REPORT_METRICS, across_seed_effects, effects_vs_reference, evaluate_screen


def _table(rng, shift: dict[str, float]) -> pd.DataFrame:
    ids = [f"1HNA{i:03d}" for i in range(14)] + [f"1HNC{i:03d}" for i in range(10)]
    df = pd.DataFrame({"patient_id": ids, "center": ["A"] * 14 + ["C"] * 10})
    for m in REPORT_METRICS:
        df[m] = rng.normal(100.0, 5.0, 24)
    for m, s in shift.items():
        df[m] = df[m] + s
    return df


def test_screen_pass_and_fail_paths():
    rng = np.random.default_rng(0)
    v1 = _table(rng, {})
    good = {}
    for i, s in enumerate(("RBF-301", "RBF-302", "RBF-303")):
        t = v1.copy()
        t["bone_mae_hu"] -= 20 + i
        t["dense_bone_mae_hu"] -= 30
        good[s] = t
    eff = {s: effects_vs_reference(t, v1, s, REPORT_METRICS)[0] for s, t in good.items()}
    across, pp = across_seed_effects(good, v1, REPORT_METRICS)
    res = evaluate_screen(eff, across, pp)
    assert res["all_pass"], res
    assert across.set_index("metric").loc["bone_mae_hu", "seed_sd_of_delta_means"] > 0

    bad = {s: t.assign(soft_mae_hu=t["soft_mae_hu"] + 3.0) for s, t in good.items()}
    eff = {s: effects_vs_reference(t, v1, s, REPORT_METRICS)[0] for s, t in bad.items()}
    across, pp = across_seed_effects(bad, v1, REPORT_METRICS)
    res = evaluate_screen(eff, across, pp)
    assert not res["all_pass"]
    failed = {c["criterion"] for c in res["criteria"] if not c["pass"]}
    assert any(c.startswith("soft_mae_upper_ci") for c in failed)
    assert "NOT_ACCEPTED" in res["decision"]


def test_severe_single_patient_regression_fails_screen():
    rng = np.random.default_rng(1)
    v1 = _table(rng, {})
    runs = {}
    for s in ("RBF-301", "RBF-302", "RBF-303"):
        t = v1.copy()
        t["bone_mae_hu"] -= 20
        t["dense_bone_mae_hu"] -= 30
        t.loc[3, "mae_hu"] += 9.0
        runs[s] = t
    eff = {s: effects_vs_reference(t, v1, s, REPORT_METRICS)[0] for s, t in runs.items()}
    across, pp = across_seed_effects(runs, v1, REPORT_METRICS)
    res = evaluate_screen(eff, across, pp)
    crit = {c["criterion"]: c["pass"] for c in res["criteria"]}
    assert crit["no_severe_patient_regression"] is False
    assert not res["all_pass"]
