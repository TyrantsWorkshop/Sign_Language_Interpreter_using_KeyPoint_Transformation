"""
dataset.py — PopSign ASL loader using pre-extracted .npy keypoint files.
Run extract.py ONCE first, then this loads .npy files at full speed.
"""

import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit

from config import (
    TRAIN_CSV, LABEL_MAP_JSON, KAGGLE_DATA_DIR,
    MAX_FRAMES, FRAME_STEP, N_KEYPOINTS, LABELS_PATH, MIN_KEYPOINT_COVERAGE,
)

KEYPOINTS_DIR = KAGGLE_DATA_DIR / "keypoints"


# ── Inference helper ──────────────────────────────────────────────────────────

def extract_keypoints_from_frame(results):
    """
    Convert one MediaPipe Holistic result to a flat (225,) float32 vector.
    Layout:
      left_hand  21 * (x,y,z) -> 63
      right_hand 21 * (x,y,z) -> 63
      pose       33 * (x,y,z) -> 99
      total -> 225
    """
    out = np.zeros(N_KEYPOINTS, dtype=np.float32)

    def fill_block(landmarks, offset, n_landmarks):
        if not landmarks:
            return
        for i, lm in enumerate(landmarks.landmark[:n_landmarks]):
            j = offset + i * 3
            out[j] = lm.x
            out[j + 1] = lm.y
            out[j + 2] = lm.z

    fill_block(results.left_hand_landmarks, 0, 21)
    fill_block(results.right_hand_landmarks, 63, 21)
    fill_block(results.pose_landmarks, 126, 33)
    return out


# ── Augmentation ──────────────────────────────────────────────────────────────

def random_temporal_crop(kp):
    T = len(kp)
    if T <= MAX_FRAMES:
        return kp
    start = np.random.randint(0, T - MAX_FRAMES)
    return kp[start:start + MAX_FRAMES]

def center_temporal_crop(kp):
    T = len(kp)
    if T <= MAX_FRAMES:
        return kp
    start = max((T - MAX_FRAMES) // 2, 0)
    return kp[start:start + MAX_FRAMES]

def random_speed(kp, low=0.7, high=1.3):
    T = len(kp)
    new_len = max(4, int(T * np.random.uniform(low, high)))
    idx = np.linspace(0, T - 1, new_len).astype(int)
    return kp[idx]

def random_mirror(kp):
    kp = kp.copy()
    lh, rh = kp[:, :63].copy(), kp[:, 63:126].copy()
    kp[:, :63] = rh
    kp[:, 63:126] = lh
    for s in range(0, 126, 3):
        kp[:, s] = -kp[:, s]
    return kp

def random_noise(kp, sigma=0.005):
    return kp + (np.random.randn(*kp.shape) * sigma).astype(np.float32)

def random_scale(kp, low=0.85, high=1.15):
    return kp * np.random.uniform(low, high)


# ── Padding ───────────────────────────────────────────────────────────────────

def pad_to_max(kp):
    T = len(kp)
    if T > MAX_FRAMES:
        kp = kp[:MAX_FRAMES]
        T  = MAX_FRAMES
    pad_len  = MAX_FRAMES - T
    pad_mask = torch.zeros(MAX_FRAMES, dtype=torch.bool)
    if pad_len > 0:
        kp = np.concatenate([kp, np.zeros((pad_len, N_KEYPOINTS), dtype=np.float32)])
        pad_mask[T:] = True
    return kp, pad_mask


# ── Dataset ───────────────────────────────────────────────────────────────────

class PopSignDataset(Dataset):
    def __init__(self, records, label_map, augment=False):
        self.records   = records.reset_index(drop=True)
        self.label_map = label_map
        self.augment   = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        row      = self.records.iloc[idx]
        npy_path = KEYPOINTS_DIR / f"{row['sequence_id']}.npy"

        try:
            kp = np.load(str(npy_path))
        except Exception as e:
            raise RuntimeError(f"Failed to load keypoint file: {npy_path}") from e

        if len(kp) < 4:
            raise RuntimeError(f"Keypoint file too short (<4 frames): {npy_path}")

        if self.augment:
            kp = random_speed(kp)
            if np.random.random() < 0.5:
                kp = random_mirror(kp)
            kp = random_noise(kp)
            kp = random_scale(kp)
            kp = random_temporal_crop(kp)
        else:
            kp = center_temporal_crop(kp)
        kp, pad_mask = pad_to_max(kp)
        return (torch.from_numpy(kp), pad_mask, self.label_map[row['sign']])


# ── DataLoader factory ────────────────────────────────────────────────────────

def _validate_and_filter_keypoints(df: pd.DataFrame, min_coverage: float = MIN_KEYPOINT_COVERAGE) -> pd.DataFrame:
    """
    Keep only rows that have an extracted keypoint .npy file.
    Fail fast when extraction coverage is too low.
    """
    existing_ids = {
        p.stem for p in KEYPOINTS_DIR.glob("*.npy")
    }
    if not existing_ids:
        raise RuntimeError(
            f"No keypoint files found in {KEYPOINTS_DIR}. "
            "Run: python extract.py"
        )

    seq_ids = df["sequence_id"].astype(str)
    present_mask = seq_ids.isin(existing_ids)
    covered = int(present_mask.sum())
    total = int(len(df))
    coverage = covered / max(total, 1)

    print(
        f"Keypoint coverage: {covered}/{total} "
        f"({coverage * 100:.2f}%)"
    )

    if coverage < min_coverage:
        missing = total - covered
        raise RuntimeError(
            "Insufficient keypoint coverage for reliable training. "
            f"Missing {missing} clips ({(1.0 - coverage) * 100:.2f}%). "
            "Run: python extract.py"
        )

    if covered < total:
        print(f"Dropping {total - covered} samples with missing keypoints.")

    return df[present_mask].reset_index(drop=True)

def build_dataloaders(batch_size=64):
    df = pd.read_csv(TRAIN_CSV)
    with open(LABEL_MAP_JSON) as f:
        label_map = json.load(f)

    df = df[df['sign'].isin(label_map)].reset_index(drop=True)
    df = _validate_and_filter_keypoints(df)
    print(f"Total samples: {len(df)}  |  Classes: {df['sign'].nunique()}")
    print(f"Avg samples per class: {len(df)/df['sign'].nunique():.0f}")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train_idx, val_idx = next(splitter.split(df, groups=df['participant_id']))
    train_df, val_df = df.iloc[train_idx], df.iloc[val_idx]

    print(f"Train: {len(train_df)}  |  Val: {len(val_df)}")
    print(f"Train signers: {train_df['participant_id'].nunique()}  "
          f"Val signers: {val_df['participant_id'].nunique()}")

    train_ds = PopSignDataset(train_df, label_map, augment=True)
    val_ds   = PopSignDataset(val_df,   label_map, augment=False)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=0, pin_memory=False, drop_last=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                          num_workers=0, pin_memory=False)
    return train_dl, val_dl


# ── Save labels for inference ─────────────────────────────────────────────────

def save_labels_for_inference():
    with open(LABEL_MAP_JSON) as f:
        label_map = json.load(f)
    with open(LABELS_PATH, 'w') as f:
        json.dump(label_map, f, indent=2)
    print(f"Saved {len(label_map)} labels to {LABELS_PATH}")


# ── Sanity check ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    save_labels_for_inference()
    total = len(list(KEYPOINTS_DIR.glob("*.npy")))
    print(f".npy files found: {total}  (run extract.py if this is 0)")
    if total == 0:
        print("Run:  python extract.py  first!")
    else:
        train_dl, val_dl = build_dataloaders(batch_size=8)
        kp, mask, labels = next(iter(train_dl))
        print(f"Batch keypoints : {kp.shape}")
        print(f"Non-zero frames : {(kp.abs().sum(-1)>0).float().mean():.2%}")
