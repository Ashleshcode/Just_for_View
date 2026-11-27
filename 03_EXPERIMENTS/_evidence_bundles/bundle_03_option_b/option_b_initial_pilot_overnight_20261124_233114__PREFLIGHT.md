# Option B Overnight Initial Pilot — Preflight

**Timestamp:** 2026-11-24T23:31:14+05:30 (report dir created)  
**Verdict:** PREFLIGHT PASS — ready to launch four authorised arms only.

## Identity
- HEAD: `03ce1c8f57d082a3e83ba4c8bf3930c192e8503b` (matches expected)
- Branch: `experiment/native-fov-patch-unet-2026-11-21` (matches expected)
- Pre-existing dirty/untracked research files: preserved (not staged)

## Environment
- Python: `<W1>\.venv\Scripts\python.exe` — 3.11.7
- Torch: 2.6.0+cu124; CUDA available; device NVIDIA GeForce RTX 4060 Laptop GPU (8.0 GiB)
- Driver: 616.92; nvidia-smi temp ~54°C at idle
- AC power: BatteryStatus=2 (ON_AC_POWER), charge 100%
- `OPTION_B_TRAINING_AUTHORISED` / `OPTION_B_VALIDATION_EVAL_AUTHORISED`: unset before launch
- Free disk (D:): ~36.04 GiB before training
- Checkpoint size estimate: ~623 MiB × 3 epochs × 4 arms ≈ 7.5 GiB → post-run free ≈ 28 GiB ≥ 15 GiB reserve

## V1 init checkpoint
- Path: `<W1>\outputs\runs\20261017_133339_unet_l1_ssim_256_hn_seed42_seed42\checkpoints\best_mae.pt`
- SHA256: `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164` — **MATCH**

## Data paths (CLI absolute; trial worktree has empty split placeholder)
- Split: `<W1>\data\splits\split_seed42.json`
- Index: `<W1>\data\processed\index.json`
- Manifest: `<W1>\data\manifests\full_manifest.csv`
- Train cohort (IDs only): n=110 (64A + 46C); Centre D absent
- Native volume cache present under trial: `outputs/native_volume_cache` (134 entries)
- Seed-101 digest reference: **absent** before M0-101 (will be created by M0-101)

## Config dry-validate (all PASS)
| Arm | seed | α | β | epochs | ckpts | primary | scheduler | early_stop |
|-----|------|---|---|--------|-------|---------|-----------|------------|
| M0_101 | 101 | 0 | 0 | 12 | 4/8/12 | 12 | none | false |
| M0_202 | 202 | 0 | 0 | 12 | 4/8/12 | 12 | none | false |
| A_101 | 101 | 14.199… | 0 | 12 | 4/8/12 | 12 | none | false |
| B_101 | 101 | 0 | 0.04717… | 12 | 4/8/12 | 12 | none | false |

## Tests
- Option B suite: **94 passed** (known G4 all-NaN synthetic warning only)
- Historical losses: **24 passed**
- CUDA smoke (synthetic 2×1×256×256 AMP fwd/bwd): **OK**

## Scope reminders
- Authorised: M0-101 → M0-202 → A-101 → B-101 only
- **Not** authorised: C-101, Protocol A real eval, G4/G5 decisions, test split access
