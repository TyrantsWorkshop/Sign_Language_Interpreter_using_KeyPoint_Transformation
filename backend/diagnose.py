"""
diagnose.py — check actual clip lengths and how many files load successfully.
Run: python diagnose.py
"""
import json
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Read config values directly so we don't need imports to work
KAGGLE_DATA_DIR = Path("data/asl-signs")
TRAIN_CSV       = KAGGLE_DATA_DIR / "train.csv"

try:
    import pyarrow  # noqa
except ImportError:
    print("Run:  pip install pyarrow  first")
    exit()

df = pd.read_csv(TRAIN_CSV)

# Sample 200 random clips
sample = df.sample(200, random_state=42)

lengths   = []
failed    = 0
type_hits = {"left_hand": 0, "right_hand": 0, "pose": 0}

for _, row in tqdm(sample.iterrows(), total=200, desc="Checking clips"):
    path = KAGGLE_DATA_DIR / row["path"]
    try:
        clip = pd.read_parquet(str(path), columns=["frame", "type", "landmark_index", "x", "y", "z"])
        n_frames = clip["frame"].nunique()
        lengths.append(n_frames)
        for t in type_hits:
            if t in clip["type"].values:
                type_hits[t] += 1
    except Exception:
        failed += 1

print(f"\n{'='*45}")
print(f"Files loaded OK : {200 - failed} / 200")
print(f"Files FAILED    : {failed} / 200")
print(f"\nRaw frame counts (before any subsampling):")
print(f"  Min    : {np.min(lengths)}")
print(f"  Max    : {np.max(lengths)}")
print(f"  Mean   : {np.mean(lengths):.1f}")
print(f"  Median : {np.median(lengths):.1f}")
print(f"\nLandmark type present in clips:")
for t, n in type_hits.items():
    print(f"  {t:12s}: {n}/200  ({n/2:.0f}%)")
print(f"\nRecommended MAX_FRAMES: {int(np.percentile(lengths, 90))}")
print(f"Recommended FRAME_STEP: 1  (don't skip any frames)")
print("="*45)
