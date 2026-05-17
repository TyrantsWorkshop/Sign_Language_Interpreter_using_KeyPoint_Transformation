"""
train.py — full training loop for the KeypointTransformer.

Usage:
    # 1. Pre-extract keypoints (do once)
    python extract.py

    # 2. Train
    python train.py

    # 3. Resume from checkpoint
    python train.py --resume checkpoints/best.pt
"""

import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm

from config import (
    DEVICE, EPOCHS, BATCH_SIZE, LR, LR_MIN, WEIGHT_DECAY,
    LABEL_SMOOTHING, GRAD_CLIP, CHECKPOINTS_DIR, SEED
)
from dataset import build_dataloaders
from model import build_model


# ── Metric helpers ────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def topk_accuracy(logits: torch.Tensor, labels: torch.Tensor, k: int = 5) -> float:
    topk = logits.topk(k, dim=-1).indices          # (B, k)
    correct = topk.eq(labels.unsqueeze(-1).expand_as(topk))
    return correct.any(dim=-1).float().mean().item()


# ── Training epoch ────────────────────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, scheduler, device):
    model.train()
    total_loss, total_acc1, total_acc5, n = 0.0, 0.0, 0.0, 0

    for kp, pad_mask, labels in tqdm(loader, desc="  Train", leave=False):
        kp, pad_mask, labels = kp.to(device), pad_mask.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(kp, pad_mask)
        loss   = criterion(logits, labels)
        loss.backward()

        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        scheduler.step()

        B = kp.size(0)
        total_loss += loss.item() * B
        total_acc1 += topk_accuracy(logits, labels, k=1) * B
        total_acc5 += topk_accuracy(logits, labels, k=5) * B
        n += B

    return total_loss / n, total_acc1 / n, total_acc5 / n


# ── Validation epoch ──────────────────────────────────────────────────────────

@torch.no_grad()
def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, total_acc1, total_acc5, n = 0.0, 0.0, 0.0, 0

    for kp, pad_mask, labels in tqdm(loader, desc="  Val", leave=False):
        kp, pad_mask, labels = kp.to(device), pad_mask.to(device), labels.to(device)
        logits = model(kp, pad_mask)
        loss   = criterion(logits, labels)

        B = kp.size(0)
        total_loss += loss.item() * B
        total_acc1 += topk_accuracy(logits, labels, k=1) * B
        total_acc5 += topk_accuracy(logits, labels, k=5) * B
        n += B

    return total_loss / n, total_acc1 / n, total_acc5 / n


# ── Main ──────────────────────────────────────────────────────────────────────

def main(resume: str = None):
    set_seed(SEED)
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Seed: {SEED}")
    print(f"Torch: {torch.__version__} | Torch CUDA: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_dl, val_dl = build_dataloaders(BATCH_SIZE)
    print(f"Steps/epoch: train={len(train_dl)} val={len(val_dl)}")

    model     = build_model(checkpoint=resume, device=str(device))
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # OneCycleLR: warm-up → peak → cosine decay in one pass
    scheduler = OneCycleLR(
        optimizer,
        max_lr       = LR,
        epochs       = EPOCHS,
        steps_per_epoch = len(train_dl),
        pct_start    = 0.1,          # 10% of steps for warm-up
        final_div_factor = LR / LR_MIN,
        anneal_strategy  = "cos",
    )

    start_epoch = 0
    if resume:
        state = torch.load(resume, map_location=device)
        start_epoch = state.get("epoch", 0) + 1
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])

    best_acc = 0.0
    history  = []

    for epoch in range(start_epoch, EPOCHS):
        t0 = time.time()
        tr_loss, tr_acc1, tr_acc5 = train_epoch(model, train_dl, criterion, optimizer, scheduler, device)
        va_loss, va_acc1, va_acc5 = val_epoch(model, val_dl, criterion, device)
        elapsed = time.time() - t0

        row = dict(
            epoch=epoch,
            tr_loss=round(tr_loss, 4), tr_acc1=round(tr_acc1, 4), tr_acc5=round(tr_acc5, 4),
            va_loss=round(va_loss, 4), va_acc1=round(va_acc1, 4), va_acc5=round(va_acc5, 4),
            lr=round(scheduler.get_last_lr()[0], 6),
        )
        history.append(row)

        flag = ""
        if va_acc1 > best_acc:
            best_acc = va_acc1
            flag = " ← best"
            torch.save({
                "epoch":     epoch,
                "model":     model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "val_acc1":  va_acc1,
            }, CHECKPOINTS_DIR / "best.pt")

        print(
            f"[{epoch:03d}/{EPOCHS}] "
            f"loss {tr_loss:.4f}/{va_loss:.4f}  "
            f"top1 {tr_acc1:.3f}/{va_acc1:.3f}  "
            f"top5 {tr_acc5:.3f}/{va_acc5:.3f}  "
            f"lr {row['lr']:.1e}  {elapsed:.0f}s{flag}"
        )

        # Save latest checkpoint every 5 epochs
        if epoch % 5 == 0:
            torch.save({
                "epoch":     epoch,
                "model":     model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            }, CHECKPOINTS_DIR / f"epoch_{epoch:03d}.pt")

        with open(CHECKPOINTS_DIR / "history.json", "w") as f:
            json.dump(history, f, indent=2)

    print(f"\nBest val top-1: {best_acc:.4f}")
    print(f"Checkpoint saved: {CHECKPOINTS_DIR / 'best.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint")
    args = parser.parse_args()
    main(args.resume)
