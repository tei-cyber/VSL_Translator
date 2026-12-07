"""
vsl_features.py -- unified 183-D body-aware landmark feature extractor for VSL Translator.

Default backend:
  - GpuTasksExtractor (MediaPipe Tasks Pose + Face + Hand on OpenGL ES GPU, ~71.5 FPS on RTX 3070)
  - Set VSL_EXTRACTOR=cpu (or let GPU init fail) to fall back automatically to legacy Holistic CPU Extractor.

Per frame (FEAT = 183 numbers, SEQ_LEN = 64 frames):
  hands      2 slots x 66 = 132   left/right hand (63 shape + 2 wrist pos rel to neck + 1 present flag)
  contact    2 wrists x 5 = 10    wrist distance to forehead, nose, chin, chest, opposite shoulder
  upper      5 points x 2 = 10    shoulders, elbows, head_top (rel to neck)
  face       13 points x 2 = 26   touch points (forehead, nose, chin, brows, eyes, mouth, lips, cheeks)
  head       1                    head roll angle
  torso      2                    shoulder->hip lean unit vector (x, y)
  pose_flag  1                    1 if body pose found
  face_flag  1                    1 if face found
"""
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

if Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json").exists():
    os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    os.environ.setdefault("__NV_PRIME_RENDER_OFFLOAD", "1")

import cv2
import numpy as np

# ----------------------------------------------------------------------------- constants & layout
IS_V2 = True
ROOT = Path(__file__).resolve().parent
TASK_MODELS_DIR = ROOT / "models" / "mediapipe_tasks"

SEQ_LEN = 64
NUM_HANDS = 2
LM = 21
PER_HAND = LM * 3 + 2 + 1                       # 63 shape + 2 wrist position + 1 present = 66
HAND_FEAT = NUM_HANDS * PER_HAND                # 132
CONTACT_PTS = ["forehead", "nose", "chin", "chest", "opp_shoulder"]
CONTACT = 2 * len(CONTACT_PTS)                  # 10
UPPER_PTS = ["shoulder_l", "shoulder_r", "elbow_l", "elbow_r", "head_top"]
UPPER = 2 * len(UPPER_PTS)                      # 10
FACE_IDX = {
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

P_SH_L, P_SH_R, P_EL_L, P_EL_R, P_WR_L, P_WR_R, P_HIP_L, P_HIP_R = 11, 12, 13, 14, 15, 16, 23, 24

CONTACT_PER_HAND = CONTACT // NUM_HANDS
FLAG_IDX = [PER_HAND - 1, 2 * PER_HAND - 1, FEAT - 2, FEAT - 1]

MIRROR_SIGN = None
BLANK_STD = 5.0

EXTRACTOR_VERSION = 3
PRESETS = {
    "legacy": dict(crop_scale=0.7, crop_shift=0.0, crop_conf=0.3, crop_max_dist=0.0, crop_hands_n=1,
                   crop_min_side=64, crop_complexity=1, enhance=False),
    "v3": dict(crop_scale=1.0, crop_shift=0.35, crop_conf=0.3, crop_max_dist=0.6, crop_hands_n=2,
               crop_min_side=48, crop_complexity=1, enhance=False),
}
DEFAULT_PRESET = "v3"
RAISE_LEVEL = 1.6


# ----------------------------------------------------------------------------- video & sequence helpers
def is_blank(bgr):
    return float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).std()) < BLANK_STD


def clip_frames(entry):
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
    return np.linspace(0, n_frames - 1, seq_len).round().astype(int)


def to_rgb_small(bgr, max_side=640):
    h, w = bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _px(lm, W, H):
    return np.array([lm.x * W, lm.y * H], np.float32)


def _clahe(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _wrap_lm(lm_list):
    return SimpleNamespace(landmark=lm_list) if lm_list else None


def hand_block(pts, wrist_rel):
    pts = np.asarray(pts, np.float32)
    rel = pts - pts[0]
    scale = np.linalg.norm(rel[9, :2]) + 1e-6
    shape = (rel / scale).reshape(-1)
    return np.concatenate([shape, np.asarray(wrist_rel, np.float32), [1.0]]).astype(np.float32)


def frame_vector(results, W, H):
    """Turn MediaPipe pose + face + hand landmarks for one frame into (183-D float32, any_hand_seen)."""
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
        if not body or p is None:
            return np.zeros(2, np.float32)
        return ((p - neck) / scale).astype(np.float32)

    face = results.face_landmarks
    have_face = face is not None

    def F(i):
        return _px(face.landmark[i], W, H) if have_face else None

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

    o = HAND_FEAT
    if body:
        base_targets = {
            "forehead": F(FACE_IDX["forehead"]),
            "nose": F(FACE_IDX["nose"]),
            "chin": F(FACE_IDX["chin"]),
            "chest": chest,
        }
        for s in range(NUM_HANDS):
            opp = shR if s == 0 else shL
            targets = dict(base_targets, opp_shoulder=opp)
            for k, name in enumerate(CONTACT_PTS):
                t = targets[name]
                if s in wrist_px and t is not None:
                    vec[o + s * len(CONTACT_PTS) + k] = np.linalg.norm(wrist_px[s] - t) / scale
    o += CONTACT

    if body:
        ups = [shL, shR, _px(pl[P_EL_L], W, H), _px(pl[P_EL_R], W, H)]
        for k, p in enumerate(ups):
            vec[o + 2 * k: o + 2 * k + 2] = rel(p)
        vec[o + 8: o + 10] = rel(F(FACE_IDX["forehead"]))
    o += UPPER

    if body and have_face:
        for k, name in enumerate(FACE_IDX):
            vec[o + 2 * k: o + 2 * k + 2] = rel(F(FACE_IDX[name]))
    o += FACE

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


def extractor_settings(conf=0.5, model_complexity=1, preset=None, **overrides):
    s = dict(version=EXTRACTOR_VERSION, feat=FEAT, seq_len=SEQ_LEN, conf=conf, model_complexity=model_complexity,
             preset=preset or DEFAULT_PRESET)
    s.update(PRESETS[s["preset"]])
    s.update({k: v for k, v in overrides.items() if v is not None})
    return s


def extractor_tag(conf=0.5, **kw):
    s = json.dumps(extractor_settings(conf, **kw), sort_keys=True)
    return hashlib.md5(s.encode()).hexdigest()[:8]


def _hand_cols(s):
    cols = list(range(s * PER_HAND, (s + 1) * PER_HAND))
    if CONTACT_PER_HAND:
        o = NUM_HANDS * PER_HAND + s * CONTACT_PER_HAND
        cols += list(range(o, o + CONTACT_PER_HAND))
    return np.array(cols)


def fill_hand_gaps(seq, max_gap):
    if max_gap <= 0:
        return seq
    seq = np.array(seq, np.float32, copy=True)
    for s in range(NUM_HANDS):
        flag = s * PER_HAND + PER_HAND - 1
        idx = np.flatnonzero(seq[:, flag] > 0.5)
        if len(idx) < 2:
            continue
        cols = _hand_cols(s)
        for a, b in zip(idx[:-1], idx[1:]):
            gap = b - a - 1
            if 0 < gap <= max_gap:
                w = (np.arange(1, gap + 1, dtype=np.float32) / (gap + 1))[:, None]
                seq[a + 1:b, cols] = (1 - w) * seq[a, cols] + w * seq[b, cols]
    return seq


def fill_hand_gaps_batch(X, max_gap):
    if max_gap <= 0 or len(X) == 0:
        return X
    return np.stack([fill_hand_gaps(x, max_gap) for x in X])


def hand_present_share(X):
    f0 = X[..., PER_HAND - 1] > 0.5
    f1 = X[..., 2 * PER_HAND - 1] > 0.5
    return (f0 | f1).mean(axis=-1)


def _describe_res(res, source, rejected, aspect, raise_level):
    info = dict(hands={}, source=source, raised={}, rejected=rejected, pose=None)
    pose = res.pose_landmarks
    if pose is not None:
        pl = pose.landmark
        info["pose"] = {k: (pl[i].x, pl[i].y, pl[i].visibility) for k, i in
                        (("sh_l", P_SH_L), ("sh_r", P_SH_R), ("el_l", P_EL_L), ("el_r", P_EL_R),
                         ("wr_l", P_WR_L), ("wr_r", P_WR_R))}
    for key, hl in (("left", res.left_hand_landmarks), ("right", res.right_hand_landmarks)):
        if hl is None:
            info["hands"][key] = None
            info["raised"][key] = False
            continue
        pts = np.array([[p.x, p.y] for p in hl.landmark], np.float32)
        info["hands"][key] = pts
        if pose is None:
            info["raised"][key] = True
            continue
        neck_y = (pl[P_SH_L].y + pl[P_SH_R].y) / 2
        sw = max(float(np.hypot((pl[P_SH_L].x - pl[P_SH_R].x) * aspect,
                                pl[P_SH_L].y - pl[P_SH_R].y)), 1e-3)
        info["raised"][key] = bool((pts[0, 1] - neck_y) / sw < raise_level)
    info["any_raised"] = any(info["raised"].values())
    return info


# ----------------------------------------------------------------------------- CPU Holistic Extractor (fallback & legacy models)
class Extractor:
    """Legacy MediaPipe Holistic CPU wrapper (used for CPU fallback and archived CPU/BiLSTM models)."""

    def __init__(self, conf=0.5, model_complexity=1, refine_face=True, tracking=False, track_conf=None,
                 crop_hands=True, preset=None, raise_level=RAISE_LEVEL, **overrides):
        import mediapipe as mp
        tc = conf if track_conf is None else track_conf
        self.settings = extractor_settings(conf, model_complexity, preset, **overrides)
        self.model = mp.solutions.holistic.Holistic(
            static_image_mode=not tracking, model_complexity=model_complexity,
            refine_face_landmarks=refine_face, min_detection_confidence=conf, min_tracking_confidence=tc)
        self.crop_hands = crop_hands
        s = self.settings
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=s["crop_hands_n"],
            model_complexity=s["crop_complexity"], min_detection_confidence=s["crop_conf"],
        ) if crop_hands else None
        self.raise_level = raise_level
        self.backend = "CPU (Legacy Holistic)"
        self.last = {}

    def close(self):
        if self.model is not None:
            self.model.close()
        if self.hands is not None:
            self.hands.close()

    def _fill_hands_from_crops(self, res, src, source):
        s = self.settings
        pl = res.pose_landmarks.landmark
        H, W = src.shape[:2]

        def P(i):
            return np.array([pl[i].x * W, pl[i].y * H], np.float32)

        scale = max(float(np.linalg.norm(P(P_SH_L) - P(P_SH_R))), 40.0 if s["preset"] == "legacy" else 20.0)
        side = int(max(s["crop_scale"] * scale, s["crop_min_side"]))
        if side > min(W, H):
            if s["preset"] == "legacy":
                return res, 0
            side = min(W, H)
        found = {"left": res.left_hand_landmarks, "right": res.right_hand_landmarks}
        rejected = 0
        for key, wi, ei in (("left", P_WR_L, P_EL_L), ("right", P_WR_R, P_EL_R)):
            if found[key] is not None:
                continue
            if s["preset"] != "legacy" and pl[wi].visibility < 0.3:
                continue
            wr, el = P(wi), P(ei)
            c = wr + s["crop_shift"] * (wr - el)
            x0 = int(np.clip(c[0] - side / 2, 0, W - side))
            y0 = int(np.clip(c[1] - side / 2, 0, H - side))
            crop = src[y0:y0 + side, x0:x0 + side]
            crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_CUBIC if side < 256 else cv2.INTER_AREA)
            if s["enhance"]:
                crop = _clahe(crop)
            r = self.hands.process(np.ascontiguousarray(crop))
            if not r.multi_hand_landmarks:
                continue
            best = None
            for hl in r.multi_hand_landmarks:
                w0 = np.array([x0 + hl.landmark[0].x * side, y0 + hl.landmark[0].y * side], np.float32)
                d = float(np.linalg.norm(w0 - wr)) / scale
                if best is None or d < best[0]:
                    best = (d, hl)
            if s["crop_max_dist"] and best[0] > s["crop_max_dist"]:
                rejected += 1
                continue
            pts = [SimpleNamespace(x=(x0 + p.x * side) / W, y=(y0 + p.y * side) / H, z=p.z)
                   for p in best[1].landmark]
            found[key] = SimpleNamespace(landmark=pts)
            source[key] = "crop"
        return SimpleNamespace(pose_landmarks=res.pose_landmarks, face_landmarks=res.face_landmarks,
                               left_hand_landmarks=found["left"], right_hand_landmarks=found["right"]), rejected

    def __call__(self, rgb, full_rgb=None):
        H, W = rgb.shape[:2]
        res = self.model.process(np.ascontiguousarray(rgb))
        source = {"left": "holistic" if res.left_hand_landmarks is not None else None,
                  "right": "holistic" if res.right_hand_landmarks is not None else None}
        rejected = 0
        if self.crop_hands and res.pose_landmarks is not None:
            res, rejected = self._fill_hands_from_crops(res, full_rgb if full_rgb is not None else rgb, source)
        self.last = _describe_res(res, source, rejected, W / H, self.raise_level)
        return frame_vector(res, W, H)


# ----------------------------------------------------------------------------- GPU MediaPipe Tasks Extractor (default)
class GpuTasksExtractor:
    """MediaPipe Tasks GPU wrapper (Pose + Face + Hand on OpenGL ES GPU) with v3 wrist-crop fallback."""

    def __init__(self, conf=0.5, model_complexity=1, refine_face=False, tracking=False, track_conf=None,
                 crop_hands=True, preset=None, raise_level=RAISE_LEVEL,
                 pose_delegate="GPU", face_delegate="GPU", hand_delegate="GPU", **overrides):
        del refine_face
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        tc = conf if track_conf is None else track_conf
        self.settings = extractor_settings(conf, model_complexity, preset, **overrides)
        self.tracking = tracking
        self.crop_hands = crop_hands
        self.raise_level = raise_level
        self.backend = "GPU (MediaPipe Tasks)"
        self.last = {}
        self.last_ms = (0.0, 0.0, 0.0)
        self._ts_ms = 0

        mode = vision.RunningMode.VIDEO if tracking else vision.RunningMode.IMAGE

        def mk_base(filename, dname):
            p = TASK_MODELS_DIR / filename
            if not p.exists():
                raise FileNotFoundError(f"Missing MediaPipe task model: {p}")
            d = mp_python.BaseOptions.Delegate.GPU if dname == "GPU" else mp_python.BaseOptions.Delegate.CPU
            return mp_python.BaseOptions(model_asset_path=str(p), delegate=d)

        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mk_base("pose_landmarker_full.task", pose_delegate),
                running_mode=mode, num_poses=1,
                min_pose_detection_confidence=conf, min_pose_presence_confidence=conf,
                min_tracking_confidence=tc,
            )
        )
        self.face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mk_base("face_landmarker.task", face_delegate),
                running_mode=mode, num_faces=1,
                min_face_detection_confidence=conf, min_face_presence_confidence=conf,
                min_tracking_confidence=tc,
            )
        )
        self.hand = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mk_base("hand_landmarker.task", hand_delegate),
                running_mode=mode, num_hands=2,
                min_hand_detection_confidence=conf, min_hand_presence_confidence=conf,
                min_tracking_confidence=tc,
            )
        )
        s = self.settings
        self.crop_hand = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mk_base("hand_landmarker.task", hand_delegate),
                running_mode=vision.RunningMode.IMAGE, num_hands=s["crop_hands_n"],
                min_hand_detection_confidence=s["crop_conf"], min_hand_presence_confidence=s["crop_conf"],
            )
        ) if crop_hands else None

    def close(self):
        for m in (self.pose, self.face, self.hand, self.crop_hand):
            if m is not None:
                m.close()

    def _assign_hands(self, hand_lms_list, pose_lm, W, H):
        if not hand_lms_list:
            return None, None
        if pose_lm is None:
            left = _wrap_lm(hand_lms_list[0]) if len(hand_lms_list) >= 1 else None
            right = _wrap_lm(hand_lms_list[1]) if len(hand_lms_list) >= 2 else None
            return left, right
        pl = pose_lm.landmark
        wrL = np.array([pl[P_WR_L].x * W, pl[P_WR_L].y * H], np.float32)
        wrR = np.array([pl[P_WR_R].x * W, pl[P_WR_R].y * H], np.float32)
        slots = {}
        for hl in hand_lms_list:
            wpx = np.array([hl[0].x * W, hl[0].y * H], np.float32)
            s = 0 if np.linalg.norm(wpx - wrL) <= np.linalg.norm(wpx - wrR) else 1
            if s in slots:
                s = 1 - s
            if s not in slots:
                slots[s] = _wrap_lm(hl)
        return slots.get(0), slots.get(1)

    def _fill_hands_from_crops(self, res, src, source, aspect):
        s = self.settings
        pl = res.pose_landmarks.landmark
        H, W = src.shape[:2]

        def P(i):
            return np.array([pl[i].x * W, pl[i].y * H], np.float32)

        scale = max(float(np.linalg.norm(P(P_SH_L) - P(P_SH_R))), 20.0)
        side = min(int(max(s["crop_scale"] * scale, s["crop_min_side"])), min(W, H))
        found = {"left": res.left_hand_landmarks, "right": res.right_hand_landmarks}
        rejected = 0
        neck_y = (pl[P_SH_L].y + pl[P_SH_R].y) / 2
        sw_h = max(float(np.hypot((pl[P_SH_L].x - pl[P_SH_R].x) * aspect,
                                  pl[P_SH_L].y - pl[P_SH_R].y)), 1e-3)
        for key, wi, ei in (("left", P_WR_L, P_EL_L), ("right", P_WR_R, P_EL_R)):
            if found[key] is not None or pl[wi].visibility < 0.3:
                continue
            if self.tracking and (pl[wi].y - neck_y) / sw_h > self.raise_level + 0.3:
                continue
            wr, el = P(wi), P(ei)
            c = wr + s["crop_shift"] * (wr - el)
            x0 = int(np.clip(c[0] - side / 2, 0, W - side))
            y0 = int(np.clip(c[1] - side / 2, 0, H - side))
            crop = src[y0:y0 + side, x0:x0 + side]
            crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_CUBIC if side < 256 else cv2.INTER_AREA)
            if s["enhance"]:
                crop = _clahe(crop)
            mp_crop = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop))
            r = self.crop_hand.detect(mp_crop)
            if not r.hand_landmarks:
                continue
            best = None
            for hl in r.hand_landmarks:
                w0 = np.array([x0 + hl[0].x * side, y0 + hl[0].y * side], np.float32)
                d = float(np.linalg.norm(w0 - wr)) / scale
                if best is None or d < best[0]:
                    best = (d, hl)
            if s["crop_max_dist"] and best[0] > s["crop_max_dist"]:
                rejected += 1
                continue
            pts = [SimpleNamespace(x=(x0 + p.x * side) / W, y=(y0 + p.y * side) / H, z=p.z) for p in best[1]]
            found[key] = SimpleNamespace(landmark=pts)
            source[key] = "crop"
        return SimpleNamespace(pose_landmarks=res.pose_landmarks, face_landmarks=res.face_landmarks,
                               left_hand_landmarks=found["left"], right_hand_landmarks=found["right"]), rejected

    def __call__(self, rgb, full_rgb=None):
        H, W = rgb.shape[:2]
        aspect = W / H
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self.tracking:
            self._ts_ms += 33
            t0 = time.perf_counter()
            pr = self.pose.detect_for_video(mp_img, self._ts_ms)
            t1 = time.perf_counter()
            fr = self.face.detect_for_video(mp_img, self._ts_ms)
            t2 = time.perf_counter()
            hr = self.hand.detect_for_video(mp_img, self._ts_ms)
            t3 = time.perf_counter()
            self.last_ms = ((t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000)
        else:
            pr = self.pose.detect(mp_img)
            fr = self.face.detect(mp_img)
            hr = self.hand.detect(mp_img)

        pose_lm = _wrap_lm(pr.pose_landmarks[0]) if pr.pose_landmarks else None
        face_lm = _wrap_lm(fr.face_landmarks[0]) if fr.face_landmarks else None
        left_lm, right_lm = self._assign_hands(hr.hand_landmarks, pose_lm, W, H)
        res = SimpleNamespace(pose_landmarks=pose_lm, face_landmarks=face_lm,
                              left_hand_landmarks=left_lm, right_hand_landmarks=right_lm)
        source = {"left": "tasks_gpu" if left_lm is not None else None,
                  "right": "tasks_gpu" if right_lm is not None else None}
        rejected = 0
        if self.crop_hands and pose_lm is not None:
            res, rejected = self._fill_hands_from_crops(res, full_rgb if full_rgb is not None else rgb, source, aspect)
        self.last = _describe_res(res, source, rejected, aspect, self.raise_level)
        return frame_vector(res, W, H)


def make_extractor(conf=0.5, tracking=False, track_conf=None, crop_hands=True, preset=None, **overrides):
    """Return GPU MediaPipe Tasks extractor by default; set VSL_EXTRACTOR=cpu or fallback if GPU unavailable."""
    mode = os.environ.get("VSL_EXTRACTOR", "gpu").strip().lower()
    if mode != "cpu":
        try:
            return GpuTasksExtractor(conf, tracking=tracking, track_conf=track_conf,
                                     crop_hands=crop_hands, preset=preset, **overrides)
        except Exception as e:
            print(f"GPU Tasks extractor unavailable ({e}); falling back to legacy Holistic CPU")
    return Extractor(conf, tracking=tracking, track_conf=track_conf, crop_hands=crop_hands,
                     preset=preset, **overrides)


def sizes_report():
    return (f"FEAT {FEAT} = hands {HAND_FEAT} + contact {CONTACT} + upper {UPPER} + face {FACE} "
            f"+ head {HEAD} + torso {TORSO} + pose {POSE_FLAG} + face flag {FACE_FLAG}; SEQ_LEN {SEQ_LEN}")
