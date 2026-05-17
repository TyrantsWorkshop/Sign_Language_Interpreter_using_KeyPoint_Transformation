"""test_train.py — run each training step one by one to find the crash."""
import torch
import torch.nn as nn

print("Step 1: imports OK")

from model import build_model
from dataset import build_dataloaders
from config import DEVICE, LR, WEIGHT_DECAY, LABEL_SMOOTHING, NUM_CLASSES

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Step 2: device = {device}")

print("Step 3: building dataloaders...")
train_dl, val_dl = build_dataloaders(batch_size=16)
print("Step 3: dataloaders OK")

print("Step 4: building model...")
model = build_model(device=str(device))
print("Step 4: model OK")

print("Step 5: creating optimizer + loss...")
criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
print("Step 5: optimizer OK")

print("Step 6: loading first batch...")
kp, pad_mask, labels = next(iter(train_dl))
print(f"Step 6: batch OK — kp={kp.shape} labels={labels.shape}")

print("Step 7: moving batch to GPU...")
kp       = kp.to(device)
pad_mask = pad_mask.to(device)
labels   = labels.to(device)
print("Step 7: GPU transfer OK")

print("Step 8: forward pass...")
model.train()
optimizer.zero_grad()
logits = model(kp, pad_mask)
print(f"Step 8: forward OK — logits={logits.shape}")

print("Step 9: loss calculation...")
loss = criterion(logits, labels)
print(f"Step 9: loss OK — loss={loss.item():.4f}")

print("Step 10: backward pass...")
loss.backward()
print("Step 10: backward OK")

print("Step 11: optimizer step...")
optimizer.step()
print("Step 11: optimizer OK")

print("\n✓ All steps passed! Training pipeline is working correctly.")
print("You can now run: python train.py")
