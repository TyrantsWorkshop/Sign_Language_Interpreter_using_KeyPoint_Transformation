"""
inference.py — real-time sign language word detection.

Runs MediaPipe on live webcam frames and feeds the keypoint sequence
into the trained KeypointTransformer to produce word predictions.
Hands the word buffer to llm_processor when a signing pause is detected.
"""

import json
import time
from collections import deque

import cv2
import numpy as np
import torch
import mediapipe as mp

from config import (
    LABELS_PATH, LABEL_MAP_JSON, CHECKPOINTS_DIR, DEVICE,
    MAX_FRAMES, N_KEYPOINTS, FRAME_STEP,
    CONFIDENCE_THRESHOLD, LIVE_CONFIDENCE_THRESHOLD, SMOOTHING_WINDOW, PAUSE_FRAMES
)
from dataset import extract_keypoints_from_frame
from model import build_model


# ── Label loading ─────────────────────────────────────────────────────────────

def load_labels() -> dict[int, str]:
    try:
        with open(LABELS_PATH) as f:
            label_map = json.load(f)
    except FileNotFoundError:
        with open(LABEL_MAP_JSON) as f:
            label_map = json.load(f)
    return {v: k for k, v in label_map.items()}   # index → gloss


# ── Hand-motion detector ──────────────────────────────────────────────────────

class MotionDetector:
    """
    Decides whether the signer is actively signing or pausing.
    We track the L2 movement of wrist landmarks between frames.
    """
    def __init__(self, window: int = PAUSE_FRAMES, threshold: float = 0.01):
        self.history   = deque(maxlen=window)
        self.threshold = threshold

    def update(self, kp: np.ndarray) -> bool:
        """Return True if the signer appears to have paused."""
        if len(self.history) > 0:
            prev = self.history[-1]
            # Compare wrist positions (indices 0:3 = left wrist, 63:66 = right wrist)
            motion = np.linalg.norm(kp[:6] - prev[:6])
            self.history.append(kp[:6].copy())
            return motion < self.threshold and len(self.history) == self.history.maxlen
        self.history.append(kp[:6].copy())
        return False


# ── Prediction smoother ───────────────────────────────────────────────────────

class PredictionSmoother:
    """
    Majority-vote over the last SMOOTHING_WINDOW predictions to reduce flicker.
    """
    def __init__(self, window: int = SMOOTHING_WINDOW):
        self.buffer = deque(maxlen=window)

    def update(self, class_idx: int, conf: float) -> tuple[int, float]:
        self.buffer.append((class_idx, conf))
        # Weighted majority vote (weight by confidence)
        votes: dict[int, float] = {}
        counts: dict[int, int] = {}
        for idx, c in self.buffer:
            votes[idx] = votes.get(idx, 0) + c
            counts[idx] = counts.get(idx, 0) + 1
        best = max(votes, key=votes.get)
        avg_conf = votes[best] / max(counts[best], 1)
        return best, avg_conf


# ── Main inference engine ─────────────────────────────────────────────────────

class SignLanguageDetector:
    def __init__(self, checkpoint: str = None, device: str = DEVICE):
        self.device  = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model   = build_model(
            checkpoint=checkpoint or str(CHECKPOINTS_DIR / "best.pt"),
            device=str(self.device),
        )
        self.model.eval()

        self.idx_to_label = load_labels()
        self.smoother     = PredictionSmoother()
        self.motion       = MotionDetector()

        self.frame_buffer : list[np.ndarray] = []    # raw keypoint frames
        self.word_sequence: list[str]        = []    # accepted words this sentence
        self.last_word    : str | None       = None  # avoid repeated same word
        self.candidate_word: str | None      = None  # live candidate before transcript accept
        self.candidate_hits: int             = 0
        self.frames_since_accept: int        = 999
        self.frame_count  : int              = 0
        self.accept_cooldown_frames: int     = 4

        mp_holistic = mp.solutions.holistic
        self.holistic = mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def _run_model(self, frames: list[np.ndarray]) -> tuple[str, float]:
        """Run the Transformer on a buffered sequence of keypoint frames."""
        kp = np.stack(frames, axis=0).astype(np.float32)  # (T, 225)
        T  = len(kp)
        pad_len  = MAX_FRAMES - T
        pad_mask = torch.zeros(MAX_FRAMES, dtype=torch.bool)
        if pad_len > 0:
            kp = np.concatenate([kp, np.zeros((pad_len, N_KEYPOINTS), dtype=np.float32)])
            pad_mask[T:] = True

        kp_t = torch.from_numpy(kp).unsqueeze(0).to(self.device)
        pm_t = pad_mask.unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(kp_t, pm_t)
            probs  = torch.softmax(logits, dim=-1)
            conf, idx = probs.max(dim=-1)

        raw_idx, raw_conf = idx.item(), conf.item()
        smooth_idx, smooth_conf = self.smoother.update(raw_idx, raw_conf)
        return self.idx_to_label.get(smooth_idx, "?"), smooth_conf

    def predict(self, sequence):
        """
        New method to bridge main.py with the Transformer model.
        Accepts a sequence of pre-extracted landmarks.
        """
        # Ensure the sequence is in list format for the internal runner
        # and trigger the existing _run_model logic
        word, confidence = self._run_model(list(sequence))
        return word, confidence

    def process_frame(self, frame_bgr: np.ndarray) -> dict:
        # 1. FIX: Flip the frame here so it acts like a mirror
        frame_bgr = cv2.flip(frame_bgr, 1)

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.holistic.process(rgb)
        kp = extract_keypoints_from_frame(results)
        hands_visible = bool(results.left_hand_landmarks or results.right_hand_landmarks)

        paused = self.motion.update(kp)
        new_word = None
        accepted_confidence = None
        self.frames_since_accept += 1

        self.frame_count += 1
        if self.frame_count % FRAME_STEP == 0:
            self.frame_buffer.append(kp)

        word, conf = None, 0.0
        live_word = None

        # Run earlier and a bit more often so live feedback works with weaker models.
        if hands_visible and len(self.frame_buffer) >= 8 and self.frame_count % 3 == 0:
            word, conf = self._run_model(self.frame_buffer[-MAX_FRAMES:])
            if conf >= LIVE_CONFIDENCE_THRESHOLD:
                live_word = word

            if live_word == self.candidate_word:
                self.candidate_hits += 1
            else:
                self.candidate_word = live_word
                self.candidate_hits = 1 if live_word else 0

            strong_prediction = conf >= (CONFIDENCE_THRESHOLD + 0.12)
            stable_prediction = conf >= CONFIDENCE_THRESHOLD and self.candidate_hits >= 2
            very_stable_prediction = conf >= (CONFIDENCE_THRESHOLD - 0.04) and self.candidate_hits >= 3
            cooldown_ready = self.frames_since_accept >= self.accept_cooldown_frames

            if cooldown_ready and (strong_prediction or stable_prediction or very_stable_prediction) and word != self.last_word:
                new_word = word
                self.last_word = word
                self.word_sequence.append(word)
                accepted_confidence = round(conf, 3)
                self.frames_since_accept = 0
                self.candidate_hits = 0
        else:
            self.candidate_word = None
            self.candidate_hits = 0

        # Draw skeleton overlay (text will now be readable!)
        annotated = self._draw_skeleton(frame_bgr.copy(), results, word, conf)

        return {
            "word": live_word,
            "accepted_word": new_word,
            "accepted_confidence": accepted_confidence,
            "sequence": list(self.word_sequence),
            "paused": paused,
            "confidence": round(conf, 3),
            "annotated_frame": annotated,
        }

    def reset_sentence(self):
        """Call after flushing the word sequence to the LLM."""
        self.word_sequence = []
        self.last_word     = None
        self.candidate_word = None
        self.candidate_hits = 0
        self.frames_since_accept = 999
        self.frame_buffer.clear()
        self.smoother.buffer.clear()

    def _draw_skeleton(self, frame, results, word, conf) -> np.ndarray:
        mp_draw = mp.solutions.drawing_utils
        mp_styles = mp.solutions.drawing_styles

        if results.left_hand_landmarks:
            mp_draw.draw_landmarks(frame, results.left_hand_landmarks,
                                   mp.solutions.hands.HAND_CONNECTIONS,
                                   mp_styles.get_default_hand_landmarks_style())
        if results.right_hand_landmarks:
            mp_draw.draw_landmarks(frame, results.right_hand_landmarks,
                                   mp.solutions.hands.HAND_CONNECTIONS,
                                   mp_styles.get_default_hand_landmarks_style())
        if results.pose_landmarks:
            mp_draw.draw_landmarks(frame, results.pose_landmarks,
                                   mp.solutions.pose.POSE_CONNECTIONS)

        return frame

    def __del__(self):
        self.holistic.close()
