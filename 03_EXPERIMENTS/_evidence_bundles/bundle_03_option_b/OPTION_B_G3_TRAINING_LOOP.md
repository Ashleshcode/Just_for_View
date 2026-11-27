# Option B G3 training-loop integration

**Status:** CODE COMPLETE / **TRAINING NOT AUTHORISED**

## Entrypoint

`scripts/train_occupancy_intensity_pilot.py`

1. Load/merge YAML + `validate_pilot_config` + `reject_test_split`
2. `--dry-validate-config` → exit 0 (no data/checkpoint/CUDA)
3. Require `OPTION_B_TRAINING_AUTHORISED=1` **and** explicit `--arm` **before** any dataset/checkpoint/CUDA factory
4. Only then: SHA-verify init checkpoint, open train split (never test), build `UNetWithOccupancy`, run loop

Historical `scripts/train_native_patch.py` is unchanged.

## Loop module

`src/synthrad_sct/training/option_b_training_loop.py`

- 12 epochs, constant LR, checkpoints at 4/8/12 (`epoch_12_primary.pt`)
- Nested Option B loss; α=0/β=0 omit graph; M0/B dormant occ-head (`requires_grad=False`, not in Adam)
- Abort on non-finite loss → `ABORT.json` (not a completed run)
- Unique run dir (fail if exists)
- Provenance: `run_manifest.json`, `epoch_logs.jsonl`, `epoch_digests.json`

## Seed-101 matched digests

Store directory (default `outputs/runs/option_b_pilot/_seed101_digest_store/`):

- First seed-101 arm atomically writes immutable `seed101_draw_digest_reference.json`
- Later seed-101 arms compare per-epoch digests fail-closed
- Seed **202** computes digests for logging only and **does not** join the reference

Digests use `matched_seed101_digest_table` / `build_epoch_patient_sequence` (no volume I/O).

## C gate

Necessary: valid G5 artifact via `--c-gate-artifact` (`validate_c_gate_artifact`).  
Sufficient: still requires `OPTION_B_TRAINING_AUTHORISED=1` and explicit user intent to run C.  
G4 is documentation-only and is not consulted.

## V1 SHA gate

Expected: `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164`  
Implemented in `load_v1_generator_weights` / `verify_file_sha256`. Not executed against the real checkpoint in the coding task.
