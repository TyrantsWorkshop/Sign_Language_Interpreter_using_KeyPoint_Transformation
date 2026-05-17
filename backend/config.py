# config.py — settings for PopSign ASL (Kaggle asl-signs competition)

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR        = Path(__file__).parent
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"

# ── Kaggle dataset paths ──────────────────────────────────────────────────────
# After downloading from Kaggle, extract everything into backend/data/asl-signs/
# Your folder should look like:
#   backend/data/asl-signs/train.csv
#   backend/data/asl-signs/sign_to_prediction_index_map.json
#   backend/data/asl-signs/train_landmark_files/{participant_id}/{sequence_id}.parquet
KAGGLE_DATA_DIR  = ROOT_DIR / "data" / "asl-signs"
TRAIN_CSV        = KAGGLE_DATA_DIR / "train.csv"
LABEL_MAP_JSON   = KAGGLE_DATA_DIR / "sign_to_prediction_index_map.json"
LANDMARK_DIR     = KAGGLE_DATA_DIR / "train_landmark_files"

# Legacy WLASL paths (unused now — kept so imports don't break)
LABELS_PATH     = ROOT_DIR / "labels.json"

CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Dataset ──────────────────────────────────────────────────────────────────
# PopSign ASL: 250 signs, ~700 videos per sign, 47 Deaf adult signers
NUM_CLASSES     = 250
MAX_FRAMES      = 24        # pad / truncate every clip to this many frames
FRAME_STEP      = 1        # subsample every Nth frame (reduces sequence length)

# ── Keypoint layout ───────────────────────────────────────────────────────────
# We extract ONLY hand + pose landmarks from the parquet files, dropping face.
# Left hand: 21 × 3 = 63
# Right hand: 21 × 3 = 63
# Pose:       33 × 3 = 99
# Total: 225  ← same as before, model architecture unchanged
N_KEYPOINTS     = (21 + 21 + 33) * 3   # = 225

# ── Model ────────────────────────────────────────────────────────────────────
MODEL_DIM       = 256
N_HEADS         = 8
N_LAYERS        = 4
MLP_DIM         = 512
DROPOUT         = 0.4       # higher than before — 700 samples/class still needs regularisation

# ── Training ─────────────────────────────────────────────────────────────────
BATCH_SIZE      = 64        # can go higher since we have more data
EPOCHS          = 60
LR              = 1e-3
LR_MIN          = 1e-5
WEIGHT_DECAY    = 5e-4      # stronger L2 regularisation
LABEL_SMOOTHING = 0.2
GRAD_CLIP       = 1.0
SEED            = 42

# Data quality checks
# Fail early if too many pre-extracted clips are missing (prevents training on invalid data).
MIN_KEYPOINT_COVERAGE = 0.98

# ── Inference ────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.32
LIVE_CONFIDENCE_THRESHOLD = 0.16
SMOOTHING_WINDOW     = 5
PAUSE_FRAMES         = 15

# ── NVIDIA NIM API ───────────────────────────────────────────────────────────
NVIDIA_API_KEY  = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
LLM_MODEL       = "meta/llama-3.3-70b-instruct"
LLM_MAX_TOKENS  = 256

LUXIA_API_KEY   = os.getenv("LUXIA_API_KEY", "")
LUXIA_BASE_URL  = os.getenv("LUXIA_BASE_URL", "https://bridge.luxiacloud.com/luxia/v1")

DEVICE = "cuda"   # change to "cpu" if no CUDA GPU
