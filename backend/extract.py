"""
extract.py — convert all PopSign parquet clips to .npy files.
Uses ThreadPoolExecutor (memory-safe on Windows) with 4 workers.

Run ONCE before training:
    python extract.py
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

KAGGLE_DATA_DIR = Path("data/asl-signs")
TRAIN_CSV       = KAGGLE_DATA_DIR / "train.csv"
KEYPOINTS_DIR   = KAGGLE_DATA_DIR / "keypoints"
KEYPOINTS_DIR.mkdir(exist_ok=True)

N_KEYPOINTS = 225
TYPE_CONFIG = {
    "left_hand":  (0,   21),
    "right_hand": (63,  21),
    "pose":       (126, 33),
}


def process_one(args):
    row_path, seq_id = args
    out_path = KEYPOINTS_DIR / f"{seq_id}.npy"
    if out_path.exists():
        return "skip"
    try:
        df = pd.read_parquet(
            str(KAGGLE_DATA_DIR / row_path),
            columns=["frame", "type", "landmark_index", "x", "y", "z"]
        )
        df = df[df["type"].isin(TYPE_CONFIG.keys())]
        if df.empty:
            return "fail"

        frames = sorted(df["frame"].unique())
        T = len(frames)
        if T < 4:
            return "fail"

        frame_to_idx = {f: i for i, f in enumerate(frames)}
        df = df.copy()
        df["frame_idx"] = df["frame"].map(frame_to_idx)

        result = np.zeros((T, N_KEYPOINTS), dtype=np.float32)
        for lm_type, (col_start, n_lm) in TYPE_CONFIG.items():
            sub = df[(df["type"] == lm_type) & (df["landmark_index"] < n_lm)]
            if sub.empty:
                continue
            fi = sub["frame_idx"].values.astype(np.int32)
            li = sub["landmark_index"].values.astype(np.int32)
            result[fi, col_start + li * 3]     = sub["x"].values
            result[fi, col_start + li * 3 + 1] = sub["y"].values
            result[fi, col_start + li * 3 + 2] = sub["z"].values

        np.nan_to_num(result, copy=False, nan=0.0)
        np.save(str(out_path), result)
        return "ok"
    except Exception as e:
        return "fail"


def main():
    df   = pd.read_csv(TRAIN_CSV)
    jobs = [(row["path"], row["sequence_id"]) for _, row in df.iterrows()]

    already = len(list(KEYPOINTS_DIR.glob("*.npy")))
    remaining = len(jobs) - already
    print(f"Total clips  : {len(jobs)}")
    print(f"Already done : {already}")
    print(f"To process   : {remaining}")
    print(f"Workers      : 4 threads (memory-safe)\n")

    if remaining == 0:
        print("All clips already extracted!")
        return

    ok = skip = fail = 0
    # ThreadPoolExecutor — shares memory, safe on Windows
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(process_one, j): j for j in jobs}
        with tqdm(total=len(jobs), desc="Extracting") as pbar:
            for future in as_completed(futures):
                r = future.result()
                if r == "ok":   ok   += 1
                elif r == "skip": skip += 1
                else:           fail += 1
                pbar.set_postfix(ok=ok, skip=skip, fail=fail)
                pbar.update(1)

    print(f"\nDone.  OK={ok}  Skipped={skip}  Failed={fail}")
    print(f"Total .npy files: {len(list(KEYPOINTS_DIR.glob('*.npy')))}")


if __name__ == "__main__":
    main()
