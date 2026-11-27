# Implementation trace (G0–G6)

| Req | Location |
|-----|----------|
| G0 G4 doc-only decisions | `docs/OPTION_B_G0_PROTOCOL_DECISIONS.md`; `evaluation/g4_warning.py` |
| G0 constant LR / 12 ep / save 4,8,12 | `configs/occupancy_intensity_pilot/_base_option_b.yaml`; `training/occupancy_intensity_pilot.py` (`validate_pilot_config`, `should_save_checkpoint`) |
| G1 OccupancyHead | `models/occupancy_head.py` (`make_occupancy_head` RNG isolation) |
| G1 wrapper HU-safe | `models/unet_with_occupancy.py` (`forward` HU-only by default; `return_occupancy=True`) |
| G2 SoftDice / L_occ | `losses/option_b_losses.py` (`occupancy_loss`) |
| G2 L_cond voxelwise | `losses/option_b_losses.py` (`conditional_intensity_loss`) |
| G2 nested assembler | `losses/option_b_losses.py` (`option_b_total_loss`); omit-on-zero α/β |
| G3 pilot control | `training/occupancy_intensity_pilot.py`; `scripts/train_occupancy_intensity_pilot.py` (fail-closed) |
| G3 matched digests | `matched_seed101_digest_table` + `assert_matched_digests` |
| G3 arm configs | `configs/occupancy_intensity_pilot/*.yaml` |
| G4 evaluator | `evaluation/g4_warning.py` |
| G5 decision harness | `evaluation/pilot_decision_harness.py` (NI, G1–G3, A/B signals, C gate; G4 excluded from gate) |
| G6 tests | `tests/occupancy_intensity_pilot/test_option_b_synthetic_acceptance.py` |
