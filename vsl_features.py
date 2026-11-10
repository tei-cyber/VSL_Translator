"""
vsl_features.py -- shared landmark features for the VSL word model.

Everything that turns a camera/video frame into model input lives here, so the dataset builder,
the trainer and any live/webcam app use exactly the same code (a mismatch here silently ruins accuracy).

Per frame:   2 hand slots (slot 0 = MediaPipe "Left", slot 1 = "Right"), each with 66 numbers:
               63  hand SHAPE: 21 landmarks x (x, y, z), wrist moved to the origin and divided by the
                   wrist -> middle-knuckle length (so the shape does not depend on where the hand is)
                2  WRIST POSITION in the frame (x - 0.5, y - 0.5): keeps where the hand is, so the model
                   can tell "up" from "down". Without this, movement is lost.
                1  PRESENT flag (1 = hand seen, 0 = missing; a missing hand is all zeros)
             -> FEAT = 2 x 66 = 132 numbers per frame.
Per video:   resampled to SEQ_LEN = 32 evenly spaced frames.
"""
import os
from pathlib import Path

import cv2
import numpy as np

SEQ_LEN = 32
NUM_HANDS = 2
LM = 21
PER_HAND = LM * 3 + 2 + 1          # 63 shape + 2 wrist position + 1 present flag = 66
FEAT = NUM_HANDS * PER_HAND        # 132
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/latest/hand_landmarker.task")


def hand_block(pts):
    """pts: (21, 3) normalised MediaPipe landmarks -> 66 numbers (shape 63, wrist xy 2, present 1)."""
    pts = np.asarray(pts, np.float32)
    wrist_xy = pts[0, :2] - 0.5                     # where the hand is in the frame (centred on the image)
    rel = pts - pts[0]                              # shape: wrist at origin
    scale = np.linalg.norm(rel[9, :2]) + 1e-6       # wrist -> middle-finger knuckle
    shape = (rel / scale).reshape(-1)
    return np.concatenate([shape, wrist_xy, [1.0]]).astype(np.float32)


def frame_vector(hands):
    """hands: list of (pts (21,3), label) where label is 'Left', 'Right' or None -> FEAT numbers."""
    vec = np.zeros((NUM_HANDS, PER_HAND), np.float32)
    taken, unlabelled = set(), []
    for pts, label in hands:
        slot = {"Left": 0, "Right": 1}.get(label)
        if slot is None or slot in taken:
            unlabelled.append(pts)
            continue
        vec[slot] = hand_block(pts)
        taken.add(slot)
    for pts in unlabelled:
        free = [s for s in range(NUM_HANDS) if s not in taken]
        if not free:
            break
        vec[free[0]] = hand_block(pts)
        taken.add(free[0])
    return vec.reshape(-1)


# sign that mirrors one hand block: negate the x of every landmark and the wrist x
MIRROR_SIGN = np.ones(PER_HAND, np.float32)
MIRROR_SIGN[0:LM * 3:3] = -1.0                   # x of landmarks 0..20
MIRROR_SIGN[LM * 3] = -1.0                       # wrist x


def sample_indices(n_frames, seq_len=SEQ_LEN):
    """Evenly spaced frame indices -> the resampling used for every video."""
    return np.linspace(0, n_frames - 1, seq_len).round().astype(int)


def to_rgb_small(bgr, max_side=640):
    """Downscale for speed. Landmarks are normalised, so detection results are unchanged in meaning."""
    h, w = bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class LandmarkDetector:
    """Returns [(pts (21,3), 'Left'|'Right'|None), ...] for one RGB frame.
    Legacy mp.solutions API if available (mediapipe 0.10.18), otherwise the Tasks API (downloads a model)."""

    def __init__(self, conf=0.5, task_path="hand_landmarker.task", max_hands=2):
        import mediapipe as mp
        self.mp = mp
        self.legacy = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
        if self.legacy:
            self.det = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=max_hands,
                                                min_detection_confidence=conf, min_tracking_confidence=conf)
        else:
            task = Path(task_path)
            if not task.exists():
                import urllib.request
                urllib.request.urlretrieve(HAND_MODEL_URL, str(task))
            opts = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(task)),
                running_mode=mp.tasks.vision.RunningMode.IMAGE, num_hands=max_hands,
                min_hand_detection_confidence=conf, min_hand_presence_confidence=conf)
            self.det = mp.tasks.vision.HandLandmarker.create_from_options(opts)

    def __call__(self, rgb):
        if self.legacy:
            res = self.det.process(np.ascontiguousarray(rgb))
            if not res.multi_hand_landmarks:
                return []
            return [(np.array([[p.x, p.y, p.z] for p in lm.landmark], np.float32),
                     hd.classification[0].label)
                    for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness)]
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self.det.detect(img)
        return [(np.array([[p.x, p.y, p.z] for p in lm], np.float32),
                 hd[0].category_name if hd else None)
                for lm, hd in zip(res.hand_landmarks, res.handedness)]


# --- mirror augmentation (numpy) -----------------------------------------------------------------
def mirror_np(x):
    """Mirror a (..., FEAT) sequence: swap the two hands and negate every x. Used to check the augmentation."""
    x = np.asarray(x, np.float32).reshape(x.shape[:-1] + (NUM_HANDS, PER_HAND)).copy()
    x = x[..., ::-1, :] * MIRROR_SIGN
    return x.reshape(x.shape[:-2] + (FEAT,))
