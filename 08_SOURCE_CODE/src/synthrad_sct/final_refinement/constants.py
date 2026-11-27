"""Frozen constants for the final V1-preserving bone refinement experiment."""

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

RUN_ROOT = REPO_ROOT / "outputs" / "runs" / "final_v1_preserving_bone_refinement_20261126"
REPORT_ROOT = REPO_ROOT / "outputs" / "reports" / "final_v1_preserving_bone_refinement_audit_20261126"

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

GATE_TAU = 0.5
CAP_PERCENTILE = 99.5
CAP_CLAMP_HU = (200.0, 1200.0)
CAP_HIST_BIN_HU = 1.0
CAP_HIST_MAX_HU = 4096.0

HEAD_MID_CHANNELS = 32
OCC_INIT_PRIOR = 0.1  # occupancy output bias = logit(0.1): gate closed at initialisation

HUBER_SCALE_HU = 1000.0
HUBER_BETA = 0.05  # in HU/1000 units -> 50 HU transition

CALIBRATION_SEED = 300
CALIBRATION_N_BATCHES = 32
CALIBRATION_MIN_EVALUABLE = 16

ARM = "RBF"
SEEDS = (301, 302, 303)
RUN_IDS = tuple(f"RBF-{s}" for s in SEEDS)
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

TRAIN_AUTH_ENV = "FINAL_RBF_TRAINING_AUTHORISED"
TRAIN_AUTH_VALUE = "RBF-301|RBF-302|RBF-303"
EVAL_AUTH_ENV = "FINAL_RBF_VALIDATION_EVAL_AUTHORISED"
EVAL_AUTH_VALUE = "RBF-ONE-TIME-VALIDATION"

BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 42

# Frozen bins for reference-HU error/recall reporting.
HU_BINS = ((200.0, 500.0), (500.0, 1000.0), (1000.0, 1500.0), (1500.0, 3071.0))

# Predeclared internal engineering screen (not clinical tolerances).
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
