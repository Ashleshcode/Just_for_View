# Option B implementation coding audit (G0–G6)

**Date:** 2026-11-24  
**HEAD (start=end):** `03ce1c8f57d082a3e83ba4c8bf3930c192e8503b`  
**Branch:** `experiment/native-fov-patch-unet-2026-11-21`  
**Option B freeze SHA:** `11b8c5fa67fc684dcdba313b54d76562db7c3152baeed750a2b22f76ec1b491d`  
**Training authorisation:** **NOT GRANTED**

## Outcome

Coding + synthetic CPU tests completed. **27/27** acceptance tests passed.  
No training, inference, patient-array access, checkpoint load/edit, CUDA init, commit, or push.

## G0–G6 status

| Gate | Status | Notes |
|------|--------|-------|
| G0 | **Implemented** | `docs/OPTION_B_G0_PROTOCOL_DECISIONS.md`; G4 doc-only; constant LR; 12 ep |
| G1 | **Implemented** | `OccupancyHead` + `UNetWithOccupancy`; HU path independent; RNG-isolated init |
| G2 | **Implemented** | Nested Option B loss in `option_b_losses.py`; dense-aux preserved |
| G3 | **Partial** | Pilot configs + validators + digest assert + fail-closed trainer entry; **full data train loop not executed** (refuses without separate auth; loop body left for authorised run task) |
| G4 | **Implemented** | `g4_warning.py` + synthetic tests; not executed on real val |
| G5 | **Implemented** | `pilot_decision_harness.py` on pre-aggregated metrics; fail-closed vs test/Protocol B; not run on real data |
| G6 | **Implemented** | 27 synthetic CPU tests, all PASS |

## Objective / arms

\[
L=100(L1_{\mathrm{valid}}+\alpha L_{\mathrm{occ}}+\beta L_{\mathrm{cond}})+50(1-\mathrm{SSIM})
\]

| Arm | α | β |
|-----|--:|--:|
| M0 | 0 | 0 |
| A | 14.199217784778483 | 0 |
| B | 0 | 0.04717660999999788 |
| C | frozen α | frozen β (config present; launch blocked until `c_gate_satisfied`) |

## Files added (this task)

**Source:**  
`src/synthrad_sct/models/occupancy_head.py`  
`src/synthrad_sct/models/unet_with_occupancy.py`  
`src/synthrad_sct/losses/option_b_losses.py`  
`src/synthrad_sct/training/occupancy_intensity_pilot.py`  
`src/synthrad_sct/evaluation/g4_warning.py`  
`src/synthrad_sct/evaluation/pilot_decision_harness.py`  
`scripts/train_occupancy_intensity_pilot.py`  
`docs/OPTION_B_G0_PROTOCOL_DECISIONS.md`

**Configs:** `configs/occupancy_intensity_pilot/{_base_option_b,M0_101,M0_202,A_101,B_101,C_101}.yaml`

**Tests:** `tests/occupancy_intensity_pilot/test_option_b_synthetic_acceptance.py`

**Unchanged:** historical `train_native_patch.py`, dense-aux loss path, pre-existing dirty `docs/NATIVE_PATCH_FULL_TRAINING_REPORT.md`, all prior reports.

## Explicit non-actions

- No real data / caches / checkpoints accessed  
- No training / inference / val-test evaluation  
- No commit / push / staging  
- Test split remains sealed  

See `unresolved_items.md` and `run_readiness_checklist.md`.
