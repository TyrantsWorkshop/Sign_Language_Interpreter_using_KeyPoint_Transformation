"""
test_model.py — test the trained model directly with your webcam.
No frontend, no FastAPI, no LLM — just raw model predictions on camera.

Run: python test_model.py
Press Q to quit.
"""

import cv2
import json
import numpy as np
import torch
import mediapipe as mp
from pathlib import Path

from model import build_model
from config import CHECKPOINTS_DIR, LABELS_PATH, MAX_FRAMES, N_KEYPOINTS, DEVICE

# ── Load model ────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

model = build_model(checkpoint=str(CHECKPOINTS_DIR / "best.pt"), device=str(device))
model.eval()
print("Model loaded.")

with open(LABELS_PATH) as f:
    label_map = json.load(f)
idx_to_label = {v: k for k, v in label_map.items()}
print(f"Vocabulary: {len(idx_to_label)} signs")

# ── MediaPipe Hands ───────────────────────────────────────────────────────────
mp_hands  = mp.solutions.hands
mp_draw   = mp.solutions.drawing_utils
hands_det = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# ── Frame buffer ──────────────────────────────────────────────────────────────
frame_buffer = []

def extract_kp(results) -> np.ndarray:
    left  = np.zeros(63, dtype=np.float32)
    right = np.zeros(63, dtype=np.float32)
    if results.multi_hand_landmarks and results.multi_handedness:
        for lm, handed in zip(results.multi_hand_landmarks, results.multi_handedness):
            coords = np.array([[l.x, l.y, l.z] for l in lm.landmark], dtype=np.float32).flatten()
            if handed.classification[0].label == "Left":
                right = coords
            else:
                left = coords
    return np.concatenate([left, right, np.zeros(99, dtype=np.float32)])

def run_model(frames):
    kp = np.stack(frames, axis=0).astype(np.float32)
    T  = len(kp)
    pad_mask = torch.zeros(MAX_FRAMES, dtype=torch.bool)
    if T < MAX_FRAMES:
        kp = np.concatenate([kp, np.zeros((MAX_FRAMES - T, N_KEYPOINTS), dtype=np.float32)])
        pad_mask[T:] = True
    else:
        kp = kp[:MAX_FRAMES]

    with torch.no_grad():
        logits = model(
            torch.from_numpy(kp).unsqueeze(0).to(device),
            pad_mask.unsqueeze(0).to(device)
        )
        probs = torch.softmax(logits, dim=-1)
        # Top 3 predictions
        top3  = probs[0].topk(3)
        return [(idx_to_label[i.item()], c.item()) for i, c in zip(top3.indices, top3.values)]

# ── Webcam loop ───────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("\nWebcam open. Sign a word and watch the predictions.")
print("Press Q to quit.\n")

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands_det.process(rgb)

    kp = extract_kp(results)
    frame_buffer.append(kp)
    if len(frame_buffer) > MAX_FRAMES:
        frame_buffer.pop(0)

    # Draw hand skeleton
    if results.multi_hand_landmarks:
        for lm in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

    # Run model every 3 frames
    if frame_count % 3 == 0 and len(frame_buffer) >= 8:
        preds = run_model(frame_buffer)

        # Display top 3 on screen
        y = 40
        for i, (word, conf) in enumerate(preds):
            color = (0, 220, 80) if i == 0 else (160, 160, 160)
            thickness = 2 if i == 0 else 1
            cv2.putText(frame, f"{'→' if i==0 else ' '} {word}: {conf:.1%}",
                        (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8 if i == 0 else 0.6, color, thickness, cv2.LINE_AA)
            y += 35

        # Print top prediction to terminal every 15 frames
        if frame_count % 15 == 0:
            print(f"Top: {preds[0][0]} ({preds[0][1]:.1%})  |  "
                  f"2nd: {preds[1][0]} ({preds[1][1]:.1%})  |  "
                  f"3rd: {preds[2][0]} ({preds[2][1]:.1%})")

    # Instructions
    cv2.putText(frame, "Q = quit", (12, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

    cv2.imshow("Sign Language Model Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands_det.close()
