"""Frozen constants for conservative bone-core refinement (final experiment)."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MAIN_REPO_ROOT = Path(r"<W1>")

V1_RUN_DIR = MAIN_REPO_ROOT / "outputs" / "runs" / "20261017_133339_unet_l1_ssim_256_hn_seed42_seed42"
V1_CHECKPOINT = V1_RUN_DIR / "checkpoints" / "best_mae.pt"
V1_SHA256 = "7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164"
V1_ARCH = {"in_channels": 1, "out_channels": 1, "base_channels": 64, "num_downs": 8}
V1_IMAGE_SIZE = (256, 256)
V1_MIN_MASK_FRACTION = 0.01
V1_AUGMENTATION = {
    "enabled": True,
    "horizontal_flip": True,
    "rotation_deg": 7,
    "translation_fraction": 0.02,
    "scale_min": 0.95,
    "scale_max": 1.05,
    "mri_intensity_aug": False,
}

SPLIT_PATH = MAIN_REPO_ROOT / "data" / "splits" / "split_seed42.json"
INDEX_PATH = MAIN_REPO_ROOT / "data" / "processed" / "index.json"
MANIFEST_PATH = MAIN_REPO_ROOT / "data" / "manifests" / "full_manifest.csv"
NATIVE_CACHE = REPO_ROOT / "outputs" / "native_volume_cache"

RUN_ROOT = REPO_ROOT / "outputs" / "runs" / "bone_core_refinement_final_20261126"
REPORT_ROOT = REPO_ROOT / "outputs" / "reports" / "bone_core_refinement_final_audit_20261126"
CONFIG_ROOT = REPO_ROOT / "configs" / "bone_core_refinement_final"

CT_MIN_HU = -1024.0
CT_MAX_HU = 3071.0
BONE_HU = 200.0
DENSE_BONE_HU = 500.0
AIR_HU_MAX = -500.0

EXPECTED_TRAIN_N = 110
EXPECTED_TRAIN_CENTERS = {"A": 64, "C": 46}
EXPECTED_VAL_N = 24
EXPECTED_VAL_CENTERS = {"A": 14, "C": 10}
EXPECTED_TEST_N = 22  # counted from split IDs only; never opened
ALLOWED_CENTERS = frozenset({"A", "C"})

# Bone-core target: in-plane physical erosion of reference bone (training target only).
CORE_EROSION_MM = 2.0

# MRI-only body mask (inference correction gate). Parameters frozen before any validation.
MRI_BODY_OTSU_BINS = 256
MRI_BODY_CLOSE_MM = 3.0
MRI_BODY_OPEN_MM = 1.0
MRI_BODY_MIN_VOLUME_FRACTION = 1e-4  # of FOV voxels; fail-closed if largest CC below this

# Correction magnitude bound: training-only p99 of |V1-CT| inside eroded core.
CAP_PERCENTILE = 99.0
CAP_CLAMP_HU = (200.0, 1200.0)
CAP_HIST_BIN_HU = 1.0
CAP_HIST_MAX_HU = 4096.0

HEAD_MID_CHANNELS = 32
OCC_INIT_PRIOR = 0.05  # conservative: occupancy bias = logit(0.05)

HUBER_SCALE_HU = 1000.0
HUBER_BETA = 0.05  # 50 HU on HU/1000 scale

CALIBRATION_SEED = 450
CALIBRATION_N_BATCHES = 32
CALIBRATION_MIN_EVALUABLE = 16

# Stage 3 OOF calibration (training patients only).
OOF_N_FOLDS = 5
OOF_SEEDS = (451, 452, 453, 454, 455)
OOF_FOLD_IDS = tuple(f"OOF-{s}" for s in OOF_SEEDS)
OOF_THRESHOLD_GRID = tuple(round(x, 3) for x in [i / 100 for i in range(50, 100)] + [0.995, 0.999])
FP_GUARDRAIL_DELTA = 0.005  # vs V1 on same OOF patients; from frozen GUARDRAILS

# Stage 4 final seeds.
ARM = "BCR"
SEEDS = (401, 402, 403, 404, 405)
RUN_IDS = tuple(f"BCR-{s}" for s in SEEDS)
EPOCHS = 12
SAVE_EPOCHS = (4, 8, 12)
PRIMARY_EPOCH = 12
LEARNING_RATE = 1e-4
ADAM_BETAS = (0.9, 0.999)
WEIGHT_DECAY = 0.0
BATCH_SIZE = 2
NUM_WORKERS = 2
AMP_ENABLED = False
EMA_ENABLED = False
MAX_NONFINITE_STEPS = 5

WALL_CLOCK_CAP_HOURS = 8.0
WALL_CLOCK_RESERVE_MINUTES = 30.0

TRAIN_AUTH_ENV = "BCR_TRAINING_AUTHORISED"
TRAIN_AUTH_VALUE = "BCR-OOF|BCR-401|BCR-402|BCR-403|BCR-404|BCR-405"
EVAL_AUTH_ENV = "BCR_VALIDATION_EVAL_AUTHORISED"
EVAL_AUTH_VALUE = "BCR-ONE-TIME-VALIDATION"

BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 42

HU_BINS = ((200.0, 500.0), (500.0, 1000.0), (1000.0, 1500.0), (1500.0, 3071.0))

# Copied unchanged from prior final-refiner GUARDRAILS / 00_FROZEN_PROTOCOL.md.
# dense_bone_min_seeds_improved remains 2 (now among five seeds).
GUARDRAILS = {
    "soft_mae_upper_ci_max_hu": 1.5,
    "air_mae_upper_ci_max_hu": 3.0,
    "fp_bone_frac_upper_ci_max": 0.005,
    "overall_mae_upper_ci_max_hu": 1.5,
    "dense_bone_min_seeds_improved": 2,
    "severe_patient_overall_mae_increase_hu": 5.0,
    "severe_patient_soft_mae_increase_hu": 5.0,
    "centre_soft_mae_point_max_hu": 1.5,
    "centre_fp_bone_frac_point_max": 0.005,
}
