"""
vsl_features.py -- body-aware landmark features for the VSL word model (v2).

Everything that turns a frame into model input lives here, so the dataset builders, the trainer
and the live demo use the same code.

Per frame (FEAT = 182 numbers):
  hands    2 slots x 66 = 132  slot 0 = subject's LEFT hand, slot 1 = RIGHT. Each hand: 63 shape values
                               (21 landmarks, wrist at origin, scaled by wrist->middle-knuckle), 2 wrist
                               position values (relative to the neck), 1 present flag. Missing hand = zeros.
  contact  2 wrists x 5 = 10   distance from each wrist to: forehead, nose, chin, chest, opposite shoulder
  upper    5 points x 2 = 10   left shoulder, right shoulder, left elbow, right elbow, top of head
  face     13 points x 2 = 26  touch points: forehead, eyebrows, outer eye corners, mouth corners,
                               upper lip, lower lip, cheeks, nose, chin (positions relative to the neck)
  head     1                   head roll (angle of the eye line)
  torso    2                   lean of the shoulder->hip line (x, y, unit vector)
  pose     1                   1 if the body was found in this frame
  face_flag 1                  1 if the face was found in this frame (0 = face missing: the face values are zeros)

Coordinates: pixels, measured from the neck midpoint (midpoint of the shoulders) and divided by the
shoulder width, so a signer closer to or further from the camera gets the same numbers.
Sequences: SEQ_LEN = 64 evenly spaced frames per video.
"""
import numpy as np
import cv2

# ----------------------------------------------------------------------------- sizes
SEQ_LEN = 64
NUM_HANDS = 2
LM = 21
PER_HAND = LM * 3 + 2 + 1                       # 63 shape + 2 wrist position + 1 present = 66
HAND_FEAT = NUM_HANDS * PER_HAND                # 132
CONTACT_PTS = ["forehead", "nose", "chin", "chest", "opp_shoulder"]
CONTACT = 2 * len(CONTACT_PTS)                  # 10
UPPER_PTS = ["shoulder_l", "shoulder_r", "elbow_l", "elbow_r", "head_top"]
UPPER = 2 * len(UPPER_PTS)                      # 10
FACE_IDX = {                                    # MediaPipe face mesh indices (verify with check_holistic)
    "forehead": 10, "nose": 1, "chin": 152,
    "brow_r": 55, "brow_l": 285,
    "eye_out_r": 33, "eye_out_l": 263,
    "mouth_r": 61, "mouth_l": 291,
    "lip_up": 13, "lip_lo": 14,
    "cheek_r": 50, "cheek_l": 280,
}
FACE = 2 * len(FACE_IDX)                        # 26
HEAD = 1
TORSO = 2
POSE_FLAG = 1
FACE_FLAG = 1
FEAT = HAND_FEAT + CONTACT + UPPER + FACE + HEAD + TORSO + POSE_FLAG + FACE_FLAG   # 183

# body landmark indices (MediaPipe Pose, also used by Holistic)
P_SH_L, P_SH_R, P_EL_L, P_EL_R, P_WR_L, P_WR_R, P_HIP_L, P_HIP_R = 11, 12, 13, 14, 15, 16, 23, 24

MIRROR_SIGN = None                              # mirror augmentation is not supported in v2
BLANK_STD = 5.0                                 # a frame whose grey values barely vary is a colour overlay


# ----------------------------------------------------------------------------- video frames
def is_blank(bgr):
    """True for a solid-colour overlay frame. Real signing frames have a grey spread of ~30 or more."""
    return float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).std()) < BLANK_STD


def clip_frames(entry):
    """All non-blank BGR frames of one clip: a video file, or a folder of frame images."""
    from pathlib import Path
    path = Path(entry)
    frames = []
    if path.is_dir():
        for p in sorted(q for q in path.iterdir() if q.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}):
            img = cv2.imread(str(p))
            if img is not None and not is_blank(img):
                frames.append(img)
    else:
        cap = cv2.VideoCapture(str(path))
        ok, f = cap.read()
        while ok:
            if not is_blank(f):
                frames.append(f)
            ok, f = cap.read()
        cap.release()
    return frames


def sample_indices(n_frames, seq_len=SEQ_LEN):
    """Evenly spaced frame indices -> the resampling used for every video."""
    return np.linspace(0, n_frames - 1, seq_len).round().astype(int)


def to_rgb_small(bgr, max_side=640):
    """Downscale for speed. Landmarks are normalised, so the features keep their meaning."""
    h, w = bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ----------------------------------------------------------------------------- helpers
def _px(lm, W, H):
    return np.array([lm.x * W, lm.y * H], np.float32)


def hand_block(pts, wrist_rel):
    """pts: (21, 3) normalised hand landmarks. wrist_rel: (2,) wrist position relative to the neck.
    -> 66 numbers: 63 shape values, 2 wrist position values, 1 present flag."""
    pts = np.asarray(pts, np.float32)
    rel = pts - pts[0]                                  # shape: wrist at the origin
    scale = np.linalg.norm(rel[9, :2]) + 1e-6           # wrist -> middle-finger knuckle
    shape = (rel / scale).reshape(-1)
    return np.concatenate([shape, np.asarray(wrist_rel, np.float32), [1.0]]).astype(np.float32)


def frame_vector(results, W, H):
    """MediaPipe Holistic results for one frame -> (FEAT numbers, any_hand_seen).

    Hands are put in the slot of the nearest pose wrist, so slot 0 is the subject's left hand even if
    MediaPipe's own left/right label is mirrored. A missing body gives zeros for the body features."""
    vec = np.zeros(FEAT, np.float32)
    pose = results.pose_landmarks
    body = pose is not None
    if body:
        pl = pose.landmark
        shL, shR = _px(pl[P_SH_L], W, H), _px(pl[P_SH_R], W, H)
        hipm = (_px(pl[P_HIP_L], W, H) + _px(pl[P_HIP_R], W, H)) / 2
        neck = (shL + shR) / 2
        scale = max(float(np.linalg.norm(shL - shR)), 1.0)
        torso = hipm - neck
        lean = torso / (np.linalg.norm(torso) + 1e-6)
        chest = neck + 0.5 * torso
        wrL, wrR = _px(pl[P_WR_L], W, H), _px(pl[P_WR_R], W, H)

    def rel(p):
        """Position relative to the neck, in shoulder widths. Zeros when there is no body."""
        if not body or p is None:
            return np.zeros(2, np.float32)
        return ((p - neck) / scale).astype(np.float32)

    # ---- face points (touch targets)
    face = results.face_landmarks
    have_face = face is not None

    def F(i):
        return _px(face.landmark[i], W, H) if have_face else None

    # ---- hands -> slots by nearest pose wrist
    cands = []
    for lm in (results.left_hand_landmarks, results.right_hand_landmarks):
        if lm is not None:
            cands.append(np.array([[p.x, p.y, p.z] for p in lm.landmark], np.float32))
    slots = {}
    for pts in cands:
        wpx = pts[0, :2] * np.array([W, H], np.float32)
        if body:
            s = 0 if np.linalg.norm(wpx - wrL) <= np.linalg.norm(wpx - wrR) else 1
        else:
            s = len(slots)
        if s in slots:
            s = 1 - s
        if s in slots or s >= NUM_HANDS:
            continue
        slots[s] = (pts, wpx)
    any_hand = bool(slots)

    wrist_px = {}
    for s, (pts, wpx) in slots.items():
        wrist_px[s] = wpx
        vec[s * PER_HAND:(s + 1) * PER_HAND] = hand_block(pts, rel(wpx))

    # ---- contact: distance from each wrist to body targets, in shoulder widths (0 if unknown)
    o = HAND_FEAT
    if body:
        base_targets = {
            "forehead": F(FACE_IDX["forehead"]),
            "nose": F(FACE_IDX["nose"]),
            "chin": F(FACE_IDX["chin"]),
            "chest": chest,
        }
        for s in range(NUM_HANDS):
            opp = shR if s == 0 else shL            # slot 0 (left wrist) touches the right shoulder, etc.
            targets = dict(base_targets, opp_shoulder=opp)
            for k, name in enumerate(CONTACT_PTS):
                t = targets[name]
                if s in wrist_px and t is not None:
                    vec[o + s * len(CONTACT_PTS) + k] = np.linalg.norm(wrist_px[s] - t) / scale
    o += CONTACT

    # ---- upper body (relative to the neck)
    if body:
        ups = [shL, shR, _px(pl[P_EL_L], W, H), _px(pl[P_EL_R], W, H)]
        for k, p in enumerate(ups):
            vec[o + 2 * k: o + 2 * k + 2] = rel(p)
        vec[o + 8: o + 10] = rel(F(FACE_IDX["forehead"]))   # top of head (forehead mesh point)
    o += UPPER

    # ---- face touch points (relative to the neck)
    if body and have_face:
        for k, name in enumerate(FACE_IDX):
            vec[o + 2 * k: o + 2 * k + 2] = rel(F(FACE_IDX[name]))
    o += FACE

    # ---- head roll and torso lean
    if have_face:
        e = F(FACE_IDX["eye_out_l"]) - F(FACE_IDX["eye_out_r"])
        vec[o] = np.arctan2(e[1], e[0])
    o += HEAD
    if body:
        vec[o:o + 2] = lean
    o += TORSO

    vec[o] = 1.0 if body else 0.0
    o += POSE_FLAG
    vec[o] = 1.0 if have_face else 0.0
    return vec, any_hand


class Extractor:
    """MediaPipe Holistic wrapper. Call it on an RGB frame; returns (FEAT numbers, any_hand_seen)."""

    def __init__(self, conf=0.5, model_complexity=1, refine_face=True, tracking=False, track_conf=None):
        """tracking=False: each frame is detected on its own (what the training data used).
        tracking=True: follow the body and hands from frame to frame (live video only)."""
        import mediapipe as mp
        tc = conf if track_conf is None else track_conf
        self.model = mp.solutions.holistic.Holistic(
            static_image_mode=not tracking, model_complexity=model_complexity,
            refine_face_landmarks=refine_face, min_detection_confidence=conf, min_tracking_confidence=tc)

    def __call__(self, rgb):
        H, W = rgb.shape[:2]
        res = self.model.process(np.ascontiguousarray(rgb))
        return frame_vector(res, W, H)


def sizes_report():
    return (f"FEAT {FEAT} = hands {HAND_FEAT} + contact {CONTACT} + upper {UPPER} + face {FACE} "
            f"+ head {HEAD} + torso {TORSO} + pose {POSE_FLAG} + face flag {FACE_FLAG}; SEQ_LEN {SEQ_LEN}")
