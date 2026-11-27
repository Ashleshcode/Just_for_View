# Interpretable MRI-to-sCT (Head & Neck) — Public Research Review Archive

**Generated:** 2026-11-27T05:33:36Z  
**Purpose:** Allow an external research reviewer to inspect methodology, experiment history, aggregate results, implementation, audits, and manuscript-supporting material for IEEE-oriented writing.

This repository is **public**. It deliberately **excludes** raw medical images, model checkpoints, patient-level metric tables, case-level inventory identifiers, secrets, and challenge raw data. Dosimetry availability tables are **cohort aggregates only**.

## Start here

1. [`00_PROJECT_OVERVIEW/PROJECT_OVERVIEW.md`](00_PROJECT_OVERVIEW/PROJECT_OVERVIEW.md)
2. [`03_EXPERIMENTS/EXPERIMENT_REGISTER.md`](03_EXPERIMENTS/EXPERIMENT_REGISTER.md)
3. [`05_AUDITS_AND_REPRODUCIBILITY/LIMITATIONS_AND_OPEN_QUESTIONS.md`](05_AUDITS_AND_REPRODUCIBILITY/LIMITATIONS_AND_OPEN_QUESTIONS.md)
4. [`06_DOSIMETRY/DOSIMETRY_READINESS.md`](06_DOSIMETRY/DOSIMETRY_READINESS.md) — **NOT READY (class C)**
5. [`09_ARCHIVE_INDEX/FILE_MANIFEST.csv`](09_ARCHIVE_INDEX/FILE_MANIFEST.csv)

## Scientific bottom line (as evidenced)

- **Selected image-domain reference:** Frozen V1 full-FOV U-Net (L1+SSIM), epoch 72, SHA-256 `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164` (weights not published).
- **RBF and BCR refiners:** executed, **NOT_ACCEPTED**; V1 retained.
- **Option B:** A/B not approved to progress; **C-101 never launched**.
- **Dosimetry:** readiness class **C**; no completed patient-specific dose/DVH/gamma study in this archive.

## Worktrees inspected (labels only)

W1 original · W2 integration · W3 edge-aware · W4 feature-analysis · W5 native-patch / Option B / refiners.

See `05_AUDITS_AND_REPRODUCIBILITY/WORKTREE_PROVENANCE.md`.

## Licence / data

No new licence is granted for challenge data. Raw SynthRAD volumes are **not** included. Treat code/docs here as a research review mirror; confirm ownership before reuse beyond review.
