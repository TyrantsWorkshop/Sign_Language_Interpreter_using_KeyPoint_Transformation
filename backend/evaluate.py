"""
evaluate.py — evaluate a trained checkpoint on the train and/or validation split.

Usage:
    python evaluate.py
    python evaluate.py --split val
    python evaluate.py --checkpoint checkpoints/best.pt
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm

from config import BATCH_SIZE, CHECKPOINTS_DIR, DEVICE, LABEL_MAP_JSON, SEED
from dataset import build_dataloaders
from model import build_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def topk_accuracy(logits: torch.Tensor, labels: torch.Tensor, k: int = 5) -> float:
    topk = logits.topk(k, dim=-1).indices
    correct = topk.eq(labels.unsqueeze(-1).expand_as(topk))
    return correct.any(dim=-1).float().mean().item()


def load_label_names() -> dict[int, str]:
    with open(LABEL_MAP_JSON, "r", encoding="utf-8") as f:
        label_map = json.load(f)
    return {index: sign for sign, index in label_map.items()}


@torch.no_grad()
def evaluate_loader(model, loader, device, split_name: str, label_names: dict[int, str]) -> dict:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    total_top5 = 0.0
    total_samples = 0

    for kp, pad_mask, labels in tqdm(loader, desc=f"Eval {split_name}", leave=False):
        kp, pad_mask = kp.to(device), pad_mask.to(device)
        logits = model(kp, pad_mask)
        preds = logits.argmax(dim=-1).cpu().numpy()
        labels_np = labels.numpy()

        batch_size = len(labels_np)
        total_top5 += topk_accuracy(logits.cpu(), labels, k=5) * batch_size
        total_samples += batch_size

        y_true.extend(labels_np.tolist())
        y_pred.extend(preds.tolist())

    accuracy = accuracy_score(y_true, y_pred)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    precision_per_class, recall_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    lowest_f1_indices = np.argsort(f1_per_class)[:10]
    hardest_classes = [
        {
            "class_index": int(index),
            "label": label_names.get(int(index), str(index)),
            "precision": round(float(precision_per_class[index]), 4),
            "recall": round(float(recall_per_class[index]), 4),
            "f1": round(float(f1_per_class[index]), 4),
            "support": int(support_per_class[index]),
        }
        for index in lowest_f1_indices
    ]

    return {
        "split": split_name,
        "samples": total_samples,
        "accuracy": round(float(accuracy), 4),
        "top5_accuracy": round(float(total_top5 / max(total_samples, 1)), 4),
        "precision_macro": round(float(precision_macro), 4),
        "recall_macro": round(float(recall_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(precision_weighted), 4),
        "recall_weighted": round(float(recall_weighted), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "hardest_classes": hardest_classes,
    }


def print_metrics(metrics: dict):
    print(f"\n=== {metrics['split'].upper()} METRICS ===")
    print(f"Samples             : {metrics['samples']}")
    print(f"Accuracy            : {metrics['accuracy']:.4f}")
    print(f"Top-5 Accuracy      : {metrics['top5_accuracy']:.4f}")
    print(f"Precision (macro)   : {metrics['precision_macro']:.4f}")
    print(f"Recall (macro)      : {metrics['recall_macro']:.4f}")
    print(f"F1 Score (macro)    : {metrics['f1_macro']:.4f}")
    print(f"Precision (weighted): {metrics['precision_weighted']:.4f}")
    print(f"Recall (weighted)   : {metrics['recall_weighted']:.4f}")
    print(f"F1 Score (weighted) : {metrics['f1_weighted']:.4f}")
    print("Hardest classes by F1:")
    for item in metrics["hardest_classes"]:
        print(
            f"  - {item['label']}: "
            f"P={item['precision']:.4f} "
            f"R={item['recall']:.4f} "
            f"F1={item['f1']:.4f} "
            f"support={item['support']}"
        )


def main(checkpoint: str, split: str):
    set_seed(SEED)
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")

    train_dl, val_dl = build_dataloaders(BATCH_SIZE)
    model = build_model(checkpoint=str(checkpoint_path), device=str(device))
    label_names = load_label_names()

    if split in {"train", "both"}:
        train_metrics = evaluate_loader(model, train_dl, device, "train", label_names)
        print_metrics(train_metrics)

    if split in {"val", "both"}:
        val_metrics = evaluate_loader(model, val_dl, device, "val", label_names)
        print_metrics(val_metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(CHECKPOINTS_DIR / "best.pt"),
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "val", "both"],
        default="both",
        help="Which split to evaluate",
    )
    args = parser.parse_args()
    main(args.checkpoint, args.split)
