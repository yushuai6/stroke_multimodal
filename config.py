# config.py

import os
import random

import numpy as np
import torch


# Paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

PREPROCESSED_NPY_ROOT = os.environ.get(
    "STROKE_NPY_ROOT",
    os.path.join(PROJECT_ROOT, "data", "npy"),
)

LABEL_XLSX = os.environ.get(
    "STROKE_LABEL_XLSX",
    os.path.join(PROJECT_ROOT, "data", "clinical_labels.xlsx"),
)

SAVE_DIR = os.environ.get(
    "STROKE_SAVE_DIR",
    os.path.join(PROJECT_ROOT, "results"),
)

os.makedirs(SAVE_DIR, exist_ok=True)


# Data
MODALITIES = [
    "NonContrast",
    "MR_ADC",
    "MR_DWI",
    "MR_FLAIR",
]

CHANNEL_ORDER = {
    "NonContrast": 0,
    "MR_ADC": 1,
    "MR_DWI": 2,
    "MR_FLAIR": 3,
}

IN_CHANNELS = len(MODALITIES)

TARGET_SHAPE_ZYX = (32, 256, 256)
EXPECTED_NPY_SHAPE = (IN_CHANNELS,) + TARGET_SHAPE_ZYX

COL_CASEID_CANDIDATES = [
    "CaseID",
    "caseid",
    "case_id",
]

COL_RAW_MRS_CANDIDATES = [
    "mRS(90day)",
    "mRS(90day",
    "mRS90day",
    "stroke outcome",
]

COL_SPLIT_CANDIDATES = [
    "split",
    "Split",
]

TRAIN_POOL_SPLITS = {"train"}
EXTERNAL_TEST_SPLITS = {"external"}

# mRS 0-2: favorable; mRS 3-6: unfavorable
POSITIVE_MRS_THRESHOLD = 3


# Ordinal supervision
USE_ORDINAL_AUX = True
ORDINAL_NUM_THRESHOLDS = 6
ORDINAL_LOSS_WEIGHT = 0.20


# Cross-validation
NUM_FOLDS = 5
RANDOM_SEED = 44

DETERMINISTIC = False
CUDNN_BENCHMARK = True


def set_seed(seed: int):
    """Set random seeds."""
    global RANDOM_SEED
    RANDOM_SEED = int(seed)

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    torch.cuda.manual_seed_all(RANDOM_SEED)

    if DETERMINISTIC:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass

    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = bool(
            CUDNN_BENCHMARK
        )


# Model
CNN_BASE_CHANNELS = 24
CNN_DROPOUT = 0.10

TRANSFORMER_DIM = 256
TRANSFORMER_DEPTH = 3
TRANSFORMER_HEADS = 8
TRANSFORMER_MLP_RATIO = 4.0
TRANSFORMER_DROPOUT = 0.10


# Device
GPU_ID = int(
    os.environ.get(
        "STROKE_GPU_ID",
        "0",
    )
)

if torch.cuda.is_available():
    if GPU_ID < torch.cuda.device_count():
        DEVICE = torch.device(
            f"cuda:{GPU_ID}"
        )
        torch.cuda.set_device(GPU_ID)

        print(
            f"[INFO] Using GPU {GPU_ID}: "
            f"{torch.cuda.get_device_name(GPU_ID)}"
        )

    else:
        print(
            f"[WARNING] GPU {GPU_ID} not available. "
            "Falling back to GPU 0."
        )

        DEVICE = torch.device("cuda:0")
        torch.cuda.set_device(0)

else:
    DEVICE = torch.device("cpu")
    print("[INFO] CUDA not available. Using CPU.")


# Training
BATCH_SIZE = 2
NUM_WORKERS = 8

LR = 3e-5
WEIGHT_DECAY = 3e-4
EPOCHS = 100

EARLY_STOPPING = True
PATIENCE = 30
MIN_DELTA = 1e-4

GRAD_CLIP_NORM = 0.5
USE_AMP = True