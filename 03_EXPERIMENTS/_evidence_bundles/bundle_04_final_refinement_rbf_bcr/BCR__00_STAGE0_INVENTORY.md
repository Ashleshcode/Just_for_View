# Stage 0 — inventory and preflight (read-only)

## Repository
- Root: `<W5>`
- Branch: `experiment/native-fov-patch-unet-2026-11-21`
- HEAD: `03ce1c8f57d082a3e83ba4c8bf3930c192e8503b` (matches expected)
- Dirty/untracked preserved (54 short-status lines at start); no stage/commit/push
- Python: `<W1>\.venv\Scripts\python.exe` (torch 2.6.0+cu124, CUDA, RTX 4060 Laptop)
- Free disk at start: ~77 GB

## V1 checkpoint
- Path: `<W1>\outputs\runs\20261017_133339_unet_l1_ssim_256_hn_seed42_seed42\checkpoints\best_mae.pt`
- SHA-256 verified: `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164`

## Prior refiner (NOT re-run; result unchanged)
- Report: `outputs/reports/final_v1_preserving_bone_refinement_audit_20261126/`
- Decision: NOT_ACCEPTED (soft-tissue boundary leakage; median FP correction 2 mm from bone)
- Measured wall: ~1304 s/seed; eval 531 s for 4 arms × 24 patients

## MRI body-mask provenance
- No MRI-only body-mask builder exists in either tree.
- Existing outlines are SynthRAD-provided `mask.mha` labels (may be CT-aligned); used historically for MRI normalisation and slice retention.
- **Decision:** implement a new deterministic MRI-only body mask for the **correction gate only**.
- V1 historical path retains the provided outline for MRI normalisation / slice retention so V1 outputs stay bit-stable (changing normalisation would alter frozen V1). The provided outline is **not** used to construct or modify the correction gate.
- CT outline may be used for training-only diagnostics of MRI-mask coverage only.

## Eight acceptance criteria (copied verbatim from prior frozen protocol)
Source: `final_v1_preserving_bone_refinement_audit_20261126/00_FROZEN_PROTOCOL.md` and `GUARDRAILS` in `final_refinement/constants.py`.
Numeric limits unchanged. With five seeds: bone MAE requires all five seeds improve; dense-bone keeps `dense_bone_min_seeds_improved = 2`.

## Runtime / disk estimate (before any training)
| Stage | Estimate |
|---|---|
| 5× OOF train (12 ep) | ~1.81 h |
| OOF infer (110 patients) | ~0.76 h |
| 5× final train | ~1.81 h |
| Val eval (6 arms × 24) | ~0.88 h |
| Misc / threshold / report | ~0.17 h |
| **Total after first OOF launch** | **~5.43 h** (< 7.5 h with 30 min reserve) |
| Disk estimate | ~14 GB (77 GB free) |

**Gate:** proceed. Do not reduce folds/seeds/epochs.
