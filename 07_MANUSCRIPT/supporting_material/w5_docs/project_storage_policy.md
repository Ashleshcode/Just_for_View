# Project storage policy

**Project:** Interpretable MRI-to-sCT (SynthRAD2025 Task 1 HN, Centers A+C)  
**Effective:** 2026-10-18  
**Status:** Active for *future* training and bulk-inference launches

## Purpose

Prevent silent disk exhaustion after the 2026-10-18 removal of ~102 GB of intermediate `epoch_*.pt` files. This policy defines protected artifacts, monitoring, and the rule that **no automatic deletion** is ever performed to free space — including during training.

## Categories

### Protected — never auto-delete

- Named checkpoints: `best_mae.pt`, `best_psnr.pt`, `best_ssim.pt`, `latest.pt`, and any `best_*.pt`
- Experiment `config.yaml`, train/val CSVs, `best_scores.json`, reproducibility/environment metadata
- Research reports, metric tables, unique figures under `outputs/reports/`
- Original dataset (`SynthRAD2025/`), split manifests, essential processed indices
- Existing validation/test prediction caches under `outputs/predictions/`
- Source, tests, configs, docs, Git metadata

Removal of protected artifacts requires a **separate, explicit user-approved** process with a frozen manifest, re-hash validation, and a post-cleanup report.

### Not auto-deleted (including intermediate checkpoints)

- Intermediate `epoch_*.pt` files are **kept**. Training does not prune them.
- Named `best_*` / `latest.pt` remain protected.
- Config keys such as `training.checkpoint_retention.max_epoch_checkpoints` may appear on historical YAMLs; they are **not** an authorization to delete.

Disk safety is enforced by **warn / block preflight**, which estimates training peak as keep-all periodic dumps plus named slots. Thresholds are not relaxed to compensate. Manual cleanup, if ever needed, requires a separate explicit user-approved workflow.

### Regenerable (only after dependency check)

Examples that *may* be regenerable: `__pycache__`, tool caches, some preview PNGs, some diagnostic prediction MHAs **if** the corresponding `best_mae.pt` and scripts remain.  
**Do not** classify regenerable status by extension alone.

## Threshold defaults (Windows laptop)

Configured under optional config key `storage:` (see `storage_guard.py` defaults):

| Parameter | Default |
|-----------|--------:|
| `warning_free_gb` | 40 |
| `critical_free_gb` | 20 |
| `safety_reserve_gb` | 15 |
| `max_project_gb` | 80 |

Critical / reserve violations **block** training and bulk `evaluate.py` launches. Warnings are printed but allow launch. The guard **never deletes** files to clear a block.

## Commands

```text
python scripts/storage_report.py
python scripts/storage_preflight.py --config configs/<experiment>.yaml
python scripts/storage_preflight.py --job bulk_inference --n-patients 24 --config configs/<experiment>.yaml
python scripts/storage_cleanup_manifest.py --output outputs/reports/storage_cleanup_manifest_dryrun_<date>.json
```

## Guarded vs unguarded launch paths

| Path | Guarded? |
|------|----------|
| `scripts/train.py` | **Yes** — preflight before trainer construction |
| `scripts/evaluate.py` (split patient loop) | **Yes** — treated as bulk inference |
| `scripts/infer.py` (single patient) | **No** (lightweight; document if used in loops) |
| Ad-hoc scripts (`bone_gap_diagnostic.py`, `compare_*`, etc.) | **No** — call `storage_preflight.py` manually before large jobs |
| Direct `Pix2PixTrainer.fit()` from notebooks | **No** unless the caller runs preflight |

## Related

- Storage audit: `outputs/reports/project_storage_audit_2026-10-18.md`
- Cleanup completed: `outputs/reports/checkpoint_cleanup_2026-10-18.md`
- Implementation report: `outputs/reports/storage_guard_implementation_2026-10-18.md`
